"""MPS-only fine tuning of both native value networks. No policy loss or search edits."""
from source6 import *
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import os
import time

LAYERS = ('v_conv','v_fc1','v_fc2','cd_fc1','cd_fc2')
WEIGHTS = tuple(f'{a}.{b}' for a in LAYERS for b in ('weight','bias'))
DEVICE = 'mps'
SEED = 629178
EPOCHS = 12
BATCH = 256
PLAN = dict(device=DEVICE, fallback=False, seed=SEED, epochs=EPOCHS, batch=BATCH,
            lr=.00032, lr_end=.00003, optimizer='AdamW', wd=.001,
            horizons=[60,120,'terminal'], gain_weights=[.2,.35,.45],
            objective='0.50 smooth L1 future gain + 0.30 smooth L1 final spread + 0.20 win BCE + teacher anchor',
            pick='minimum validation composite among fine-tuned epochs; blind game test after choice',
            update=list(WEIGHTS), frozen='X4-E policy, shared encoders, belief, decoder, search, clocks, leaf formula')


def require_gpu():
    assert torch.backends.mps.is_available()
    assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '0'
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)


class Value(nn.Module):
    def __init__(self, net):
        super().__init__()
        for k in LAYERS:
            w = net.w[k+'.weight']
            layer = nn.Linear(w.shape[1], w.shape[0])
            layer.weight.data.copy_(torch.tensor(w.reshape(w.shape[:2])))
            layer.bias.data.copy_(torch.tensor(net.w[k+'.bias']))
            setattr(self, k, layer)

    def forward(self, x):
        # A channels-last linear operation equals the original pointwise convolution.
        h = F.silu(self.v_conv(x))
        v = torch.cat([h.mean(1), h.amax(1)], dim=1)
        return torch.cat((self.v_fc2(F.silu(self.v_fc1(v))),
                          self.cd_fc2(F.silu(self.cd_fc1(v)))), dim=1)

    def export(self, net):
        return {k: v.detach().cpu().numpy().reshape(net.w[k].shape).copy()
                for k,v in self.named_parameters()}


def tensors(indices, cache):
    # Copy one batch at a time. No transfer of all games into GPU storage.
    chunk = np.asarray(cache[indices], dtype=np.float32)
    return torch.from_numpy(chunk).to(DEVICE)


@torch.no_grad()
def predict(model, cache, indices):
    pred = []
    for offset in range(0,len(indices),BATCH):
        x = tensors(indices[offset:offset+BATCH], cache)
        pred.append(model(x).cpu().numpy())
    return np.concatenate(pred)


def calibration(raw, parent, train):
    # One symmetric scale per output, fitted with TRAIN ONLY. Express returns
    # in native X4-E units so the leaf formula and action priors stay fixed.
    amount = raw[:, 1:4] @ np.asarray(PLAN['gain_weights'])
    u = parent[train, 2].astype(float)
    v = amount[train]
    # Bound the influence of runaway games on output-unit calibration.
    v = np.clip(v, -np.quantile(abs(v), .95), np.quantile(abs(v), .95))
    slope = float((u@v)/max(1., u@u))
    scale = max(1., slope, float(np.std(v)/max(.01,np.std(u)))*.25)
    spread = min((500, 750, 1000, 1250, 1500, 2000, 3000, 4000),
                 key=lambda s: np.mean((np.tanh(raw[train,4]/s)-parent[train,1])**2))
    target = np.stack([.5+.5*np.sign(raw[:,4]), np.tanh(raw[:,4]/spread),
                       np.clip(amount/scale,-5,5)],axis=1).astype('f4')
    return target, amount, dict(gain_scale=scale, spread_scale=spread, slope=slope)


def composite(pred, y):
    a = F.smooth_l1_loss(pred[:,2], y[:,2], beta=.55)
    b = F.smooth_l1_loss(pred[:,1], y[:,1], beta=.4)
    c = F.binary_cross_entropy_with_logits(pred[:,0], y[:,0])
    return .50*a + .30*b + .20*c


def evaluate(pred, y, gain, scale):
    assert np.isfinite(pred).all()
    p = 1./(1.+np.exp(-pred[:,0].clip(-50.,50.)))
    return dict(loss=round(float(composite(torch.tensor(pred),torch.tensor(y))), 7),
                gain_mae=round(float(np.mean(abs(pred[:,2]*scale-gain))), 3),
                spread_mae=round(float(np.mean(abs(pred[:,1]-y[:,1]))), 5),
                brier=round(float(np.mean((p-y[:,0])**2)), 6),
                win_accuracy=round(float(np.mean((p>.5)==(y[:,0]>.5))), 5))


def train(out, net, name, raw, rows):
    require_gpu()
    cache = np.load(out/'cache'/(name+'.npy'), mmap_mode='r')
    assert cache.shape == (len(raw),225,net.width)
    ids = np.repeat(np.arange(len(rows)),596)
    idx = {k:np.flatnonzero(np.array([r['split']==k for r in rows])[ids]) for k in PARTS}
    tr, va, te = [idx[k] for k in PARTS]
    model = Value(net).to(DEVICE)
    assert all(p.device.type=='mps' for p in model.parameters())
    start = time.monotonic()
    parent = np.zeros((len(raw),3),np.float32)
    for part in (tr, va):
        parent[part] = predict(model, cache, part)
    y, amount, scales = calibration(raw, parent, tr)
    scale = scales['gain_scale']
    opt = torch.optim.AdamW(model.parameters(), lr=PLAN['lr'], weight_decay=PLAN['wd'], foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=PLAN['lr_end'])
    rng = np.random.default_rng(SEED)
    history = []
    best = None
    initial = evaluate(parent[va],y[va],amount[va],scale)
    for epoch in range(1, EPOCHS+1):
        order = rng.permutation(tr)
        losses = []
        for start_idx in range(0,len(order),BATCH):
            j = order[start_idx:start_idx+BATCH]
            x = tensors(j,cache)
            label = torch.from_numpy(y[j]).to(DEVICE)
            old = torch.from_numpy(parent[j]).to(DEVICE)
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            diff = pred-old
            # Bound drift of the learned win and spread heads while refitting returns.
            anchor = .025*diff[:,0].square().mean()+.12*diff[:,1].square().mean()+.08*diff[:,2].square().mean()
            loss = composite(pred,label) + anchor
            assert loss.device.type == 'mps'
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., foreach=False)
            opt.step()
            losses.append(loss.detach())
        schedule.step()
        torch.mps.synchronize()
        assert all(p.grad is not None and p.grad.device.type=='mps' for p in model.parameters())
        val = evaluate(predict(model,cache,va), y[va], amount[va],scale)
        record = dict(epoch=epoch, train=round(torch.stack(losses).mean().item(),7), validation=val)
        assert np.isfinite(record['train'])
        history.append(record)
        if best is None or val['loss'] < best['validation']['loss']:
            best = record
            saved = model.export(net)
    with torch.no_grad():
        for key, p in model.named_parameters():
            p.copy_(torch.from_numpy(saved[key].reshape(tuple(p.shape))).to(DEVICE))
    # The test split has no part in unit calibration or epoch selection.
    parent[te] = predict(Value(net).to(DEVICE), cache, te)
    new = predict(model,cache,te)
    groups = {}
    for title, mask in [('all',np.ones(len(te),bool)), ('Yig',np.array([YIG in r['ids'] for r in rows])[ids[te]]),
                        ('opening',te%298<100),('middle',(te%298>=100)&(te%298<250)), ('closing',te%298>=250)]:
        j = te[mask]
        groups[title] = dict(states=len(j), games=len(set(ids[j].tolist())),
                             before=evaluate(parent[j],y[j],amount[j],scale),
                             after=evaluate(new[mask],y[j],amount[j],scale))
    per_game = []
    for i in np.unique(ids[te]):
        mask = ids[te]==i
        j = te[mask]
        per_game.append(dict(id=rows[i]['id'], game=rows[i]['game'],
                             before=evaluate(parent[j],y[j],amount[j],scale),
                             after=evaluate(new[mask],y[j],amount[j],scale)))
    assert set(saved)==set(WEIGHTS) and all(np.isfinite(v).all() and not np.array_equal(v,net.w[k]) for k,v in saved.items())
    np.savez_compressed(out/(name+'.npz'), **saved)
    torch.mps.synchronize()
    report = dict(device=str(next(model.parameters()).device), torch=str(torch.__version__), fallback=False,
                  seconds=round(time.monotonic()-start,2), steps=EPOCHS*((len(tr)+BATCH-1)//BATCH),
                  parameters=sum(p.numel() for p in model.parameters()), calibration=scales, parent_valid=initial,
                  history=history, chosen=best, test=groups, games=per_game, weights=sha(out/(name+'.npz')),
                  training=sha(out/'training-plan.json'), driver_bytes_at_end=torch.mps.driver_allocated_memory())
    save(out/(name+'-training.json'),report)


if __name__ == '__main__':
    out, base = map(Path, sys.argv[1:3])
    require_gpu()
    m = module(base)
    raw = np.load(out/'cache/labels.npy')
    rows = read(out/'manifest.json')
    assert raw.shape==(len(rows)*596,5)
    assert np.max(abs(raw[:,0]+raw[:,3]-raw[:,4])) < .01
    save(out/'training-plan.json',dict(**PLAN, base=sha(base), manifest=sha(out/'manifest.json'),
                                      encoding=sha(out/'encoding.json'), script=sha(Path(__file__))))
    for name,net in zip(NETS,(m._NET_ROLL,m._NET_MAIN)):
        record = out/(name+'-training.json')
        if not record.exists():
            train(out,net,name,raw,rows)
        assert read(record)['weights']==sha(out/(name+'.npz'))
        torch.mps.empty_cache()
    print('Both value nets trained.')

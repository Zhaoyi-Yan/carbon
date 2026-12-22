"""One MPS run. No test load until a single validation-selected model is frozen."""
import os
import time
from samples import FIELDS
from source import *
from model import torch, nn, TeamValue, decode, load_model

PLAN = dict(seed=6620, epochs=32, patience=5, batch=512, lr=.0017, weight_decay=.008,
            dropout=[.12,.18],device='mps',fallback=False,
            selection='min validation mean scaled MAE over net20, net14 and future6 team margins',
            fields=FIELDS, checkpoint='value.npz',run='one training run; never select by archived forks or test',
            input='per-side visible public state including last seven frames; no player IDs, map IDs or seed')


def load(part,folder):
    data = dict(np.load(folder/(part+'.npz')))
    roster = {m['game']:m['seed'] for m in read(OUT/'split.json') if m['part']==part}
    assert all(roster[g]==seed for g,seed in zip(data['game'],data['seed']))
    item, = [r for r in read(OUT/'samples.json') if r['part']==part]
    assert item['positions']==len(data['x'])
    return data


def train(folder):
    decision=read(OUT/'decision.json')
    assert decision['passed'] and all(decision['checks'])
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and torch.backends.mps.is_available()
    start = time.monotonic()
    plan = dict(**PLAN,torch_version=str(torch.__version__),prior=sha(OUT/'decision.json'),
                split=sha(OUT/'split.json'),code={k:sha(ROOT/k) for k in ('model.py','samples.py','fit.py')})
    write(OUT/'train_plan.json',plan)
    torch.set_num_threads(1)
    torch.manual_seed(PLAN['seed'])
    torch.mps.manual_seed(PLAN['seed'])
    rng = np.random.default_rng(PLAN['seed'])
    device = torch.device('mps')
    tr,va = load('train',folder), load('validation',folder)
    def stats(v):
        return [a.astype(np.float32) for a in (v.mean(axis=(0,1),dtype='d'),
                 v.std(axis=(0,1),dtype='d').clip(min=.0001))]
    xmu,xsd = stats(tr['x'])
    ymu,ysd = stats(tr['y'][:,:,:-1])
    def tensor(v):
        return torch.from_numpy(v.astype(np.float32)).to(device)
    def feat(d):
        return tensor(np.clip((d['x']-xmu)/xsd,-6,6))
    x,valid = feat(tr),feat(va)
    y=tensor((tr['y'][:,:,:-1]-ymu)/ysd)
    w=tensor(tr['y'][:,:, -1])
    net = TeamValue(len(xmu),len(FIELDS)).to(device)
    assert next(net.parameters()).is_mps and y.is_mps and valid.is_mps
    opt = torch.optim.AdamW(net.parameters(),lr=PLAN['lr'],weight_decay=PLAN['weight_decay'],foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,PLAN['epochs'],eta_min=.00012)
    weights = tensor(np.array([3. if k in ('net20','net14','future6') else 1. for k in FIELDS[:-1]]))
    log, best, at = [], float('inf'), 0
    def margin(a):
        return a[:,0]-a[:,1]
    def robust(r):
        return ((1+r*r).sqrt()-1)*weights
    val_metrics = ['net20','net14','future6']
    file = OUT/'value.npz'
    assert not file.exists(), 'Archived model is immutable. Run in a clean output directory.'
    for epoch in range(1,PLAN['epochs']+1):
        net.train()
        losses = []
        for idx in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/PLAN['batch']))):
            ids = torch.from_numpy(idx).to(device)
            p = net(x.index_select(0,ids))
            diff = p[:,:,:-1] - y.index_select(0,ids)
            loss = robust(diff).mean()+.7*robust(margin(diff)).mean()
            logits = p[:,:, -1]
            loss = loss+.18*(torch.nn.functional.softplus(logits) - w.index_select(0,ids)*logits).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=False)
            opt.step()
            losses.append(loss.detach())
        schedule.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(v) for v in valid.split(512)]).cpu().numpy()
        error = np.abs(margin(decode(pred,ymu,ysd)-va['y'])).mean(axis=0)
        selection = np.mean([error[FIELDS.index(k)]/ysd[FIELDS.index(k)] for k in val_metrics])
        assert np.isfinite(selection)
        log.append(dict(epoch=epoch, objective=float(torch.stack(losses).mean()),val_score=float(selection),
                        **{k:float(error[FIELDS.index(k)]) for k in val_metrics}))
        if selection < best:
            best,at = selection, epoch
            state = {k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
        if epoch-at >= PLAN['patience']:
            break
    torch.mps.synchronize()
    np.savez(file,xmu=xmu,xsd=xsd,ymu=ymu,ysd=ysd,**state)
    csvout('epochs',log)
    assert file.stat().st_size < 10_000_000
    model,predict = load_model(file,device)
    # Symmetric swap including terminal probability. No repeated test selection.
    tiny = va['x'][:12]
    np.testing.assert_allclose(predict(tiny),predict(tiny[:,::-1])[:,::-1],rtol=.0001,atol=.002)
    report = dict(best_epoch=at, epochs=len(log), elapsed=round(time.monotonic()-start,2),
                  device=str(next(model.parameters()).device),weights=sha(file),
                  parameters=sum(p.numel() for p in model.parameters()), bytes=file.stat().st_size)
    write(OUT/'fit.json',report)
    for part,d in [('train',tr),('validation',va),('test',None)]:
        if d is None:
            d = load(part,folder)
        yhat = predict(d['x'])
        assert np.all(np.isfinite(yhat))
        np.savez_compressed(OUT/(part+'-predictions.npz'), **{k:d[k] for k in ('game','seed','t','y','ref')},
                            pred=yhat)
    print('MPS training and evaluation complete')


if __name__=='__main__':
    train(Path(sys.argv[1]))

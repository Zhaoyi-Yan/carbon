"""Train a new joint policy/value model, select by validation only."""
import argparse
import json
from pathlib import Path
import time
from policy import Net, np, torch
import torch.nn.functional as F


def dataset(folder, split):
    return tuple(np.load(folder/f'{split}-{k}.npy', mmap_mode='r') for k in ('x','y','v'))


def batch(data, index, device, rotation=0, flip=False):
    x, y, v = [torch.from_numpy(a[index]).to(device) for a in data]
    x, y = x.float(), y.long()
    # Clockwise action numbering, counter-clockwise spatial rotations.
    if rotation:
        x, y = [a.rot90(rotation, (-2, -1)) for a in (x, y)]
        y[:, 0] = torch.where(y[:, 0]>0, (y[:, 0]-1-rotation)%4+1, y[:, 0])
    if flip:
        x, y = [a.flip(-1) for a in (x, y)]
        y[:, 0] = torch.where((y[:, 0]==2)|(y[:, 0]==4), 6-y[:, 0], y[:, 0])
    return x, y, v


def score(net, data, device, batch_size):
    totals = np.zeros(9)
    net.eval()
    with torch.inference_mode():
        for start in range(0,len(data[0]),batch_size):
            x,y,v = batch(data, np.arange(start,min(start+batch_size,len(data[0]))), device)
            logits, pred = net(x)
            for j, scores in enumerate((logits[:,:5], logits[:,5:])):
                labels = y[:,j]
                totals[j*3:j*3+3] += [F.cross_entropy(scores,labels,ignore_index=-1,reduction='sum').item(),
                                       (scores.argmax(dim=1)==labels).sum().item(), (labels>=0).sum().item()]
            totals[6:] += (v-pred).abs().sum(0).cpu().numpy()
    return dict(worker_ce=totals[0]/totals[2], worker_acc=totals[1]/totals[2],
                base_ce=totals[3]/totals[5], base_acc=totals[4]/totals[5],
                value_mae=(totals[6:]*[160,300,850]/len(data[0])).tolist())


def train(args):
    device = args.device
    torch.manual_seed(427)
    torch.set_num_threads(3)
    rng = np.random.default_rng(427)
    path = args.out
    tr, val = [dataset(path, s) for s in ('train','valid')]
    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0002)
    size = args.batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, .003, epochs=args.epochs,
             steps_per_epoch=math.ceil(len(tr[0])/size), pct_start=.12)
    report = dict(device=device, torch=str(torch.__version__), batch_size=size, seed=427,
                  training=len(tr[0]), validation=len(val[0]), parameters=sum(p.numel() for p in net.parameters()),
                  valid=[], best_epoch=None)
    best = float('inf')
    for ep in range(args.epochs):
        start = time.monotonic()
        net.train()
        order = rng.permutation(len(tr[0]))
        for i in range(0,len(order),size):
            x,y,v = batch(tr, order[i:i+size], device, int(rng.integers(4)), rng.random()<.5)
            pi, value = net(x)
            loss = F.cross_entropy(pi[:,:5], y[:,0],ignore_index=-1) + .45*F.cross_entropy(
                pi[:,5:], y[:,1],ignore_index=-1) + .4*F.smooth_l1_loss(value, v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            scheduler.step()
        stats = score(net, val, device, size)
        report['valid'].append(dict(seconds=time.monotonic()-start, **stats))
        metric = stats['worker_ce']+.45*stats['base_ce']
        if metric < best:
            best, report['best_epoch'] = metric, ep+1
            np.savez_compressed(path/'g1.npz', **{k:p.cpu().numpy() for k,p in net.state_dict().items()})
        (path/'train.json').write_text(json.dumps(report, indent=2)+'\n')
    test = dataset(path, 'test')
    with np.load(path/'g1.npz') as w:
        net.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
    report['test'] = score(net, test, device, size)
    report['test']['n'] = len(test[0])
    report['test']['value_zero_mae'] = (np.abs(test[2]).mean(0)*[160,300,850]).tolist()
    (path/'train.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report['test'])


if __name__ == '__main__':
    import math
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    p.add_argument('--batch', type=int, default=192)
    p.add_argument('--epochs', type=int, default=12)
    train(p.parse_args())

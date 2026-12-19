"""Fit a per-worker hazard and recovery network, splitting by game and layout."""
import copy
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from risk import _predict_transport
from study import HERE, save


def dataset(work, split):
    a=[]
    for record in json.loads((HERE/'manifest.json').read_text()):
        if record['split']!=split:
            continue
        with np.load(work/'samples'/f"{record['id']}-{record['game']}.npz") as f:
            a.append((f['x'],f['y'],f['meta']))
    return tuple(np.concatenate(col) for col in zip(*a))


def buckets(x):
    # Smoothing control, using only distance home and number of nearby rivals.
    return np.rint(x[:,4]*8).astype(int)*4+np.clip(np.rint(x[:,18]*2),0,3).astype(int)


def compare(x,y,meta,params,reference):
    scores=_predict_transport(x,params)
    loss=y[:,1]
    control=reference[buckets(x)]
    top=np.argsort(scores[:,1])[-max(1,len(x)//10):]
    return dict(n=len(x),lost10=float(loss.mean()),estimate10=float(scores[:,1].mean()),
                brier10=float(np.square(scores[:,1]-loss).mean()),
                bucket_brier10=float(np.square(control-loss).mean()),
                high_decile_loss10=float(loss[top].mean()),
                recovered10=float(y[:,4].mean()),mae10=float(np.abs(scores[:,4]-y[:,4]).mean()),
                heavy_samples=int((meta[:,0]>=100).sum()))


def train(work):
    torch.set_num_threads(1)
    torch.manual_seed(3511)
    x,y,meta=dataset(work,'train')
    assert np.isfinite(x).all() and y.min()>=0 and y.max()<=1
    assert np.all(np.diff(y[:,:3],axis=1)>=0) and np.all(np.diff(y[:,3:],axis=1)>=0)
    k=buckets(x)
    reference=(np.bincount(k,y[:,1],minlength=64)+.5)/(np.bincount(k,minlength=64)+1)
    vx,vy,_=dataset(work,'valid')
    vx,vy=map(torch.from_numpy,(vx,vy))
    model=nn.Sequential(nn.Linear(32,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,6))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.012)
    xs,ys=map(torch.from_numpy,(x,y))
    importance=torch.tensor([1.2,2.,1.,.4,.75,.4])
    costs=[]
    best=float('inf')
    for epoch in range(14):
        if epoch in (9,12):
            optimizer.param_groups[0]['lr']*=.35
        for idx in torch.randperm(len(xs)).split(4096):
            out=model(xs[idx])
            cost=(F.binary_cross_entropy_with_logits(out,ys[idx],reduction='none')*importance).mean()
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            optimizer.step()
        with torch.inference_mode():
            out=model(vx)
            val=float((F.binary_cross_entropy_with_logits(out,vy,reduction='none')*importance).mean())
            costs.append(val)
            if val<best:
                best=val
                selected=epoch+1
                best_model=copy.deepcopy(model.state_dict())
    model.load_state_dict(best_model)
    params=[a.detach().numpy() for a in model.parameters()]
    np.savez(HERE/'risk.npz',*params)
    with torch.inference_mode():
        np.testing.assert_allclose(torch.sigmoid(model(vx[:2048])).numpy(),
                                   _predict_transport(vx[:2048].numpy(),params),atol=2e-6)
    report=dict(seed=3511,epochs=costs,selected=selected,train_samples=len(x))
    for split in ('valid','test','orbit'):
        data=dataset(work,split)
        report[split]=compare(*data,params,reference)
    save('fit.json',report)
    print(report['train_samples'], report['test'])


if __name__=='__main__':
    train(Path(sys.argv[1]))

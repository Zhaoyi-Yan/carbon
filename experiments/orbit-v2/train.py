"""Multi-horizon asset value. Model and blend selection never see the test or Orbit folds."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from critic import _forecast, _project

HERE = Path(__file__).resolve().parent
SCALE = [260.,450.,650.,1250.,120.,250.]
SEEDS = [271,811,1373]
WEIGHTS = [0.85,1.4,0.85,0.18,0.18,0.25]


def load(work, split):
    xs, ys, es, weights, strong = [], [], [], [], []
    for m in json.loads((HERE/'manifest.json').read_text()):
        if m['split'] != split:
            continue
        path=work/'samples'/f"{m['id']}-{m['game']}.npz"
        with np.load(path) as g:
            xs.append(g['x'])
            ys.append(g['y'])
            es.append(g['prior'])
        n=sum(bool(r) for r in m['ranks'])
        weights.extend([.60 + .40*n]*len(xs[-1]))
        strong.extend([n>0]*len(xs[-1]))
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(es),
            np.array(weights,np.float32), np.array(strong))


class Value(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.side = nn.Sequential(nn.Linear(2*width,64), nn.SiLU(), nn.Linear(64,32),
                                  nn.SiLU(), nn.Linear(32,7))
    def forward(self,x):
        z = self.side(torch.cat((x,x-x.flip(1)),dim=2))
        return z[:,0]-z[:,1]


def tensors(dataset):
    x,y,p,w,_=dataset
    return [torch.from_numpy(arr) for arr in (x,y,p,w)]


def fit(seed, train, valid):
    torch.manual_seed(seed)
    x,y,prior,w=train
    vx,vy,_,vw=valid
    model=Value(x.shape[2])
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.018)
    scale=torch.tensor(SCALE)
    weights=torch.tensor(WEIGHTS)
    target=y[:,:6]/scale
    label=(y[:,6]+1)*.5
    costs=[]
    best=float('inf')
    for epoch in range(28):
        if epoch in (16,24):
            optimizer.param_groups[0]['lr'] *= .35
        model.train()
        for ids in torch.randperm(len(x)).split(1024):
            pred=model(x[ids])
            err=F.smooth_l1_loss(pred[:,:6],target[ids],reduction='none',beta=.45)
            odds=pred[:,6]+y[ids,7]/700.
            binary=F.binary_cross_entropy_with_logits(odds,label[ids],reduction='none')
            cost=(w[ids]*((err*weights).sum(1)+.13*binary)).mean()
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred=model(vx)
            metric=(torch.abs(pred[:,:3]-vy[:,:3]/scale[:3]) @ torch.tensor([.15,.55,.30]))
            metric=float((metric*vw).sum()/vw.sum())
            costs.append(round(metric,6))
            if metric < best:
                best=metric
                chosen=copy.deepcopy(model.state_dict())
                best_epoch=epoch+1
    model.load_state_dict(chosen)
    return [p.detach().numpy() for p in model.parameters()], dict(seed=seed, best_epoch=best_epoch, loss=costs)


def evaluate(ds, models, alpha):
    x,y,prior,w,strong=ds
    raw=_forecast(x,models)
    project=_project(raw,prior,x[:,0,0]*299.,alpha)
    scores={}
    for label,mask in [('all',np.ones(len(y),bool)),('top20',strong)]:
        if not np.any(mask):
            continue
        def mae(a):
            return np.abs(a[mask]).mean(0).round(2).tolist()
        margin=y[:,7]+y[:,3]
        def err(a):
            return [round(float(v),2) for v in mae(a[:,None]-y[:,:4])]
        def by_game(a):
            return np.abs(a-y[:,1]).reshape(-1,298).mean(1)[mask[::298]]
        better=(by_game(project)<by_game(prior)).sum()
        scores[label]=dict(positions=int(mask.sum()),games=int(mask.sum()/298),
                           cash_only=err(np.zeros(len(y))),
                           prior=err(prior), v2=err(project),
                           lower_30step_mae_games=int(better),
                           per_head=[round(float(z),2) for z in mae(raw[:,:6]*np.array(SCALE)-y[:,:6])],
                           win_acc=round(float(np.mean((raw[mask,6]+y[mask,7]/700.)*margin[mask]>0)),4))
    return scores


def main(work):
    torch.set_num_threads(1)
    tr,va=load(work,'train'),load(work,'valid')
    traces=[]
    models=[]
    for seed in SEEDS:
        model,trace=fit(seed,tensors(tr),tensors(va))
        traces.append(trace)
        models.append(model)
    np.savez(HERE/'value.npz',*(v for model in models for v in model))
    x,y,prior,w,_=va
    pred=_forecast(x,models)
    val={}
    for a in [0.,.25,.50,.75,1.]:
        estimate=_project(pred,prior,x[:,0,0]*299.,a)
        mae=np.average(np.abs(estimate[:,None]-y[:,:3]),weights=w,axis=0)
        val[a]=round(float(mae @ np.array([.15,.55,.30])),4)
    alpha=min(val,key=val.get)
    if not alpha:
        raise ValueError('No validation improvement over the incumbent economic heuristic')
    config={'alpha':alpha, 'selection':val,'curves':traces,'scale':SCALE,'loss_weights':WEIGHTS}
    (HERE/'fit.json').write_text(json.dumps(config,indent=2)+'\n')
    results={s:evaluate(load(work,s),models,alpha) for s in ('valid','test','orbit')}
    (HERE/'errors.json').write_text(json.dumps(results,indent=2)+'\n')
    print('Validation',val,alpha)
    print(results['test']['all'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    main(p.parse_args().work)

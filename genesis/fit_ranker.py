"""Fit only within (root, opponent reply) differences. Group the estimates by layout."""
from pathlib import Path
import json
import sys
from policy import torch, nn, np

BUDGETS=((4,2),(16,8),(32,16),(64,32))
PENALTIES=(0,1.5,4,8,16,32)


def labels(outcomes,t):
    # Target is a 20-step economic proxy; cargo/assets are worthless at turn 299.
    k=np.clip((299-t-20)/20,0,1).astype('float32')
    cash,cargo,units,trees=outcomes[:,:,:,1,:].transpose(3,0,1,2)
    return cash+k[:,None,None]*(.55*cargo+25*units+32*trees)


def fit(tr):
    torch.manual_seed(20261219)
    torch.set_num_threads(2)
    x=torch.from_numpy(tr['x'])
    y=torch.from_numpy(labels(tr['outcomes'],tr['t']))
    y=y-y.mean(1,keepdim=True)
    model=nn.Sequential(nn.Linear(x.shape[-1],48),nn.ReLU(),nn.Linear(48,1,bias=False))
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(32):
        for index in torch.randperm(len(x)).split(48):
            pred=model(x[index]).squeeze(-1)
            diff=pred-pred.mean(1,keepdim=True)
            loss=nn.functional.smooth_l1_loss(diff,y[index]/80,beta=.45)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return dict(w1=model[0].weight.detach().numpy().T.copy(),b1=model[0].bias.detach().numpy(),
                w2=model[-1].weight.detach().numpy().T.copy()*80,b2=np.zeros(1,np.float32))


def assess(data,weights,settings):
    x,prior,raw,t,layouts=[data[k] for k in ('x','prior','outcomes','t','layout')]
    # Evaluate all budgets against the same 32 replies, not just those seen in search.
    scores=np.stack([((np.maximum(b@weights['w1']+weights['b1'],0)@weights['w2'])[...,0])
                     for b in x])
    y=labels(raw,t).mean(2)
    cash=raw[:,:,:,:,0].mean(2)
    idx=np.arange(len(y))
    rows=[]
    for n,m,penalty in settings:
        pred=scores[:,:n,:m].mean(2)+penalty*prior[:,:n]
        plan=pred.argmax(1)
        gain=y[idx,plan]-y[:,0]
        money=cash[idx,plan]-cash[:,0]
        groups=np.unique(layouts)
        per_map=np.array([gain[layouts==g].mean() for g in groups])
        boot=np.random.default_rng(127).choice(per_map,(4000,len(groups))).mean(1)
        rows.append(dict(n=n,m=m,penalty=penalty,starts=len(gain),maps=len(groups),
                         proxy_gain=float(gain.mean()),per_map_gain=float(per_map.mean()),
                         map_ci95=np.quantile(boot,[.025,.975]).tolist(),
                         changed=int(sum((x[idx,plan]!=x[:,0]).any(axis=(1,2)))),
                         cash10=float(money[:,0].mean()),cash20=float(money[:,1].mean()),
                         terminal_starts=int(sum(t>=279)),
                         terminal_gain=float(money[t>=279,1].mean()),
                         oracle_proxy=float((y[:,:n].max(1)-y[:,0]).mean())))
    return rows


def main(folder):
    with np.load(folder/'fork-train.npz') as tr:
        weights=fit(tr)
        train_shape=list(tr['x'].shape)
    np.savez(folder/'ranker.npz',**weights)
    with np.load(folder/'fork-valid.npz') as val:
        settings=[(n,m,p) for n,m in BUDGETS for p in PENALTIES]
        valid=assess(val,weights,settings)
    # Fix the operating point before touching the independent test split.
    best=max(valid,key=lambda r:r['per_map_gain'])
    penalty=best['penalty']
    with np.load(folder/'fork-test.npz') as te:
        test=assess(te,weights,[(n,m,penalty) for n,m in BUDGETS])
    result=dict(train_shape=train_shape,valid=valid,chosen=best,test=test)
    (folder/'ranker.json').write_text(json.dumps(result,indent=2)+'\n')
    print('selected',best)
    print('test',next(r for r in test if (r['n'],r['m'])==(best['n'],best['m'])))


if __name__=='__main__':
    main(Path(sys.argv[1]))

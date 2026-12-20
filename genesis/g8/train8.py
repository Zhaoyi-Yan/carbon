"""Only G8 parameters receive gradients. Weight by pre-action stakes, never outcomes."""
import os
import time
from common8 import *
from risk import _g8_prob
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED=180821
EPOCHS=35
BATCH=1024


def weight(a):
    cargo=np.minimum(a[:,2],450)/100
    rare=np.maximum(a[:,6],a[:,7])<.15
    return np.sqrt(cargo)*(1+.55*rare)


def metrics(a,params,ids):
    x,y=a[:,4:],a[:,3].astype('d')
    w=weight(a)
    raw,gru=x[:,2],x[:,3]
    p=_g8_prob(x,params)
    def summarize(mask):
        if not mask.any():
            return None
        target=y[mask]
        def scores(prob):
            z=prob[mask].astype('d').clip(.00001,.99999)
            nll=-np.where(target,np.log(z),np.log1p(-z))
            return dict(nll=float(nll.mean()),weighted=float(np.average(nll,weights=w[mask])),
                        brier=float(((z-target)**2).mean()),predicted=float(z.mean()))
        return dict(n=len(target),positives=int(target.sum()),rate=float(target.mean()),
                    G6=scores(raw),G7=scores(gru),mean=scores((raw+gru)/2),G8=scores(p))
    rare=np.maximum(raw,gru)<.10
    groups=dict(all=y>=0,heavy=a[:,2]>=200,rare=rare,rare_heavy=rare&(a[:,2]>=200),
                local=np.isin(a[:,0],ids),leaders=~np.isin(a[:,0],ids))
    return {k:summarize(mask) for k,mask in groups.items()}


def fit(out):
    assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK','0')=='0'
    assert torch.backends.mps.is_available()
    torch.manual_seed(SEED)
    device='mps'
    start=time.monotonic()
    data=np.load(out/'input.npz')
    records=json.loads((ARCH/'manifest.json').read_text())
    splits={r['layout']:r['split'] for r in records}
    assert all(splits[r['layout']]==r['split'] for r in records)
    ids=[r['index'] for r in records if r['source']=='G6']
    def parts(a):
        return [torch.tensor(d.copy(),dtype=torch.float32,device=device)
                for d in (a[:,4:],a[:,3],weight(a))]
    x,y,w=parts(data['train'])
    vx,vy,vw=parts(data['valid'])
    net=nn.Sequential(nn.Linear(x.shape[1],24),nn.Tanh(),nn.Linear(24,12),nn.Tanh(),nn.Linear(12,1)).to(device)
    initial=net[0].weight.detach().clone()
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.004)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.0005)
    def logits(x):
        return 2.5*(x[:,0]+x[:,1])+net(x).squeeze(1)
    def cost(x,y,w):
        return F.binary_cross_entropy_with_logits(logits(x),y,weight=w,reduction='sum')/w.sum()
    best=float('inf')
    curve=[]
    for epoch in range(EPOCHS):
        net.train()
        for ix in torch.randperm(len(y)).to(device).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss=cost(x.index_select(0,ix),y.index_select(0,ix),w.index_select(0,ix))
            loss.backward()
            assert net[0].weight.grad.device.type=='mps'
            opt.step()
        sch.step()
        net.eval()
        with torch.no_grad():
            validation=cost(vx,vy,vw).item()
            curve.append(validation)
            if validation<best:
                best=validation
                params=[t.detach().cpu().numpy().astype('<f2') for t in net.parameters()]
                np.savez(out/'risk.npz',*params)
                ref=logits(vx).sigmoid().cpu().numpy()
    with np.load(out/'risk.npz') as z:
        packed=[v.astype('f') for v in z.values()]
    error=float(np.max(np.abs(ref-_g8_prob(data['valid'][:,4:],packed))))
    assert error<.003,error
    change=float((net[0].weight.detach()-initial).norm().item())
    assert change>0
    report=dict(parent=G7,baseline=G6,manifest=digest(ARCH/'manifest.json'),input=digest(out/'input.npz'),
                model=digest(out/'risk.npz'),seed=SEED,epochs=EPOCHS,batch=BATCH,criterion='valid weighted NLL',
                torch=torch.__version__,device=str(net[0].weight.device),grad=str(net[0].weight.grad.device),
                fallback=False,params=sum(v.numel() for v in net.parameters()),delta_l2=change,
                peak_probability_error=error,seconds=time.monotonic()-start,curve=curve,selected=curve.index(best)+1,
                train=dict(n=len(x),positive=int(data['train'][:,3].sum())))
    for split in ('valid','test'):
        report[split]=metrics(data[split],packed,ids)
    write(out/'training.json',report)
    print(report['device'],report['selected'],report['params'],error)
    for part in ('valid','test'):
        for k,r in report[part].items():
            if r:
                print(part,k,r['n'],r['positives'],*[round(r[z]['weighted'],6) for z in ('G6','G7','mean','G8')])


if __name__=='__main__':
    fit(Path(sys.argv[1]))

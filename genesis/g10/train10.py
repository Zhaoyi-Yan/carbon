"""GPU value learning. Independent initialization, map validation and on-policy updates."""
from common10 import *
import torch
from torch import nn
import torch.nn.functional as F
import os

class Ledger(nn.Module):
    def __init__(self):
        super().__init__()
        i,a,b,o=DIMS
        self.net=nn.Sequential(nn.Linear(i,a),nn.SiLU(),nn.Linear(a,b),nn.SiLU(),nn.Linear(b,o))

    def forward(self,x):
        # Evaluate the two seats with the same function. Exact antisymmetry.
        a,b=x[:,0],x[:,1]
        u=self.net(torch.cat((a,a-b),1))
        v=self.net(torch.cat((b,b-a),1))
        return u-v


def array(net):
    return [p.detach().cpu().numpy().copy() for p in net.parameters()]


def readparams(path):
    with np.load(path) as f:
        return [f['arr_'+str(i)].astype(np.float32) for i in range(6)]


def restore(net,path):
    with torch.no_grad():
        for p,m in zip(net.parameters(),readparams(path),strict=True):
            p.copy_(torch.tensor(m,device=p.device))


def gpu():
    assert torch.backends.mps.is_available() and os.getenv('PYTORCH_ENABLE_MPS_FALLBACK','0')=='0'
    torch.manual_seed(672019)
    torch.mps.manual_seed(672019)
    torch.set_num_threads(1)
    return torch.device('mps')


def tensor(x,device):
    return torch.as_tensor(x,dtype=torch.float32,device=device)


def err(pred,y,margin):
    loss=F.smooth_l1_loss(pred[:,:6],y[:,:6],reduction='none',beta=.45)
    win=F.softplus(-y[:,6]*(pred[:,6]+margin/450.))
    return (loss[:,0]*.6+loss[:,1]+loss[:,2]*1.25+loss[:,3]*.45+
            loss[:,4]*.55+loss[:,5]*.7+win*.09)


def evaluate(net,x,y,margin):
    with torch.no_grad():
        p=torch.cat([net(a) for a in x.split(2048)])
        return float(err(p,y,margin).mean()),p.cpu().numpy()


def split(folder):
    records=json.loads((folder/'manifest.json').read_bytes())
    data=dict(np.load(folder/'data.npz'))
    data['split']=np.array([r['split'] for r in records])[data['index']]
    assert all(len({r['split'] for r in records if r['layout']==m})==1 for m in {r['layout'] for r in records})
    return data


def offline(folder):
    device=gpu()
    net=Ledger().to(device)
    data=split(folder)
    rng=np.random.default_rng(22703)
    def batch(idx):
        return [tensor(a[idx],device) for a in (data['x'],data['y']/SCALE,data['cash'])]
    train=np.where(data['split']=='train')[0]
    val=batch((data['split']=='valid')&(data['t']>=90)&(data['t']<230))
    weights=np.where((data['t'][train]>=90)&(data['t'][train]<230),2.8,1.)
    epochs=34
    opt=torch.optim.AdamW(net.parameters(),lr=.0028,weight_decay=.008)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00015)
    best=float('inf')
    report=dict(device=str(next(net.parameters()).device),torch=torch.__version__,
                initialization='random',architecture=list(DIMS),parameters=sum(p.numel() for p in net.parameters()),
                rows={s:int(sum(data['split']==s)) for s in SPLITS},midgame_weight=2.8,
                maps={s:len(set(data['index'][data['split']==s])) for s in SPLITS},epochs=[])
    for e in range(epochs):
        ids=rng.choice(train,1024*56,p=weights/weights.sum())
        x,y,c=batch(ids)
        for j in range(0,len(ids),1024):
            sl=slice(j,j+1024)
            opt.zero_grad(set_to_none=True)
            loss=err(net(x[sl]),y[sl],c[sl]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        sched.step()
        score,_=evaluate(net,*val)
        report['epochs'].append(score)
        if score<best:
            best=score
            report.update(best=e+1)
            np.savez(folder/'value0.npz',*array(net))
    assert np.isfinite(best)
    report['weights']=digest(folder/'value0.npz')
    write(folder/'offline.json',report)


if __name__=='__main__':
    offline(Path(sys.argv[1]))

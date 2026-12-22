"""One MPS fit. Select one epoch on validation, then score the held-out maps once."""
from data8 import Path,sys,H,SEED,PART,save,read,sha,BASE,np,HERE
from runtime8 import _x8_forward
import time
import os


def fit(folder):
    import torch
    from torch import nn
    from torch.nn import functional as F
    assert __debug__ and torch.backends.mps.is_available()
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    device=torch.device('mps')
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    start=time.monotonic()
    epochs=26
    batch=1024
    scales=np.array([110,155,250,340,100,140,215,290,60,90,155,210,45,55,80,105],dtype=np.float32)
    weights=[.8,1.,1.5,1.2,.3,.3,.4,.4,.3,.3,.4,.4,.15,.15,.2,.2]
    counts=read(folder/'counts.json')
    plan=read(folder/'data-plan.json')
    assert BASE==plan['parent'] and plan['features']==sha(HERE/'runtime8.py')
    assert plan['manifest']==sha(folder/'manifest.json') and plan['builder']==sha(HERE/'data8.py')
    save(folder/'fit-plan.json',dict(epochs=epochs,batch=batch,seed=SEED,data=sha(folder/'data-plan.json'),
         counts=sha(folder/'counts.json'),horizons=H,weights=weights,scale=scales.tolist(),
         selection='minimum validation mean normalized absolute error of four net margin targets',
         paired='Add 0.065 times Huber loss on branch differences after the same root and response.',
         script=sha(Path(__file__)),device='mps',fallback=False,torch=torch.__version__))
    def gpu(a):
        return torch.as_tensor(a,dtype=torch.float32,device=device)
    def load(part):
        path=folder/(part+'.npz')
        assert counts[part]['files']==sha(path)
        with np.load(path,allow_pickle=False) as z:
            x,y,m=z['x'],z['y'],z['mask']
            n=int(z['ordinary'])
        assert len(x)==n+2*counts[part]['pairs']
        return x,y,m,n
    X,Y,M,n=load('train')
    mean=X[:n].mean(axis=(0,1),dtype=np.float64).astype('f')
    inv=1/np.maximum(X[:n].std(axis=(0,1),dtype=np.float64).astype('f'),.05)
    def prepare(x,y,m):
        return gpu(np.clip((x-mean)*inv,-6,6)),gpu(y/scales),gpu(m)
    tx,ty,tm=prepare(X,Y,M)
    w=gpu(weights)

    class Economy(nn.Module):
        def __init__(self):
            super().__init__()
            self.a=nn.Linear(60,192)
            self.b=nn.Linear(384,192)
            self.c=nn.Linear(192,96)
            self.d=nn.Linear(96,16)
        def forward(self,x):
            a=F.silu(self.a(x))
            joint=torch.cat((a,a.flip(1)),dim=2)
            b=F.silu(self.b(joint))
            h=F.dropout(b,.10,self.training)
            return self.d(F.silu(self.c(h)))

    model=Economy().to(device)
    assert all(p.is_mps for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=.0016,weight_decay=.008,foreach=False)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.00012)

    def delta(z):
        return z[:,0,:4]-z[:,1,:4]

    def evaluate(data):
        x,y,m,n0=data
        model.eval()
        with torch.inference_mode():
            z=gpu(np.clip((x-mean)*inv,-6,6))
            pred=torch.cat([model(slice_) for slice_ in z.split(2048)]).cpu().numpy()*scales
        margin=lambda v:v[:,0,:4]-v[:,1,:4]
        def mae(d,mask):
            return (abs(d)*mask).sum(0)/mask.sum(0)
        err=margin(pred)-margin(y)
        loss=mae(err[:n0],m[:n0])
        other=mae(margin(y)[:n0],m[:n0])
        mask=m[n0::2]*m[n0+1::2]
        paired=err[n0::2]-err[n0+1::2]
        return dict(loss=float((loss/scales[:4]).mean()),margin_mae=loss.tolist(),
                    no_change_mae=other.tolist(),
                    fork_mae=mae(paired[:,:2],mask[:,:2]).tolist(),n=n0),pred

    valid=load('validation')
    history=[]
    best=None
    steps=0
    pairs=counts['train']['pairs']
    for epoch in range(epochs):
        model.train()
        order=rng.permutation(n)
        for start_at in range(0,n,batch):
            obs=order[start_at:start_at+batch]
            pick=n+2*rng.integers(pairs,size=48)
            ix=np.concatenate((obs,pick,pick+1))
            index=torch.as_tensor(ix,dtype=torch.long,device=device)
            a,b,m=[v.index_select(0,index) for v in (tx,ty,tm)]
            opt.zero_grad(set_to_none=True)
            z=model(a)
            err=F.smooth_l1_loss(z,b,reduction='none',beta=.55)
            total=(err*w*m.repeat(1,4)[:,None,:]).sum(2).mean()/sum(weights)
            diff=delta(z)-delta(b)
            margin=F.smooth_l1_loss(diff,torch.zeros_like(diff),reduction='none',beta=.7)
            pair=diff[-96:-48]-diff[-48:]
            pm=m[-96:-48]*m[-48:]
            reg=F.smooth_l1_loss(pair,torch.zeros_like(pair),reduction='none',beta=.8)
            loss=total+.65*(margin*m).mean()+.065*(reg*pm).sum()/pm.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.5,foreach=False)
            opt.step()
            steps+=1
        schedule.step()
        v,_=evaluate(valid)
        assert np.isfinite(v['loss'])
        history.append(dict(epoch=epoch+1,**v))
        if best is None or v['loss']<best[0]:
            best=(v['loss'],epoch+1,{k:p.detach().cpu().clone() for k,p in model.state_dict().items()})
    model.load_state_dict(best[2])
    test=load('test')
    metrics,pred=evaluate(test)
    torch.mps.synchronize()
    params=dict(mean=mean,inv=inv,scale=scales)
    for name in ('a','b','c','d'):
        params[name+'w']=best[2][name+'.weight'].numpy().T.copy()
        params[name+'b']=best[2][name+'.bias'].numpy().copy()
    file=folder/'economy.npz'
    np.savez_compressed(file,**params)
    cpu=_x8_forward(test[0][:512],params)
    np.testing.assert_allclose(cpu,pred[:512],rtol=2e-4,atol=.01)
    np.testing.assert_allclose(_x8_forward(test[0][:512,::-1],params),cpu[:,::-1],rtol=2e-5,atol=.001)
    record=dict(device=str(next(model.parameters()).device),fallback=False,steps=steps,epochs=history,
                params=sum(p.numel() for p in model.parameters()),chosen_epoch=best[1],test=metrics,
                cpu_max_difference=float(abs(cpu-pred[:512]).max()),elapsed=time.monotonic()-start,
                script=sha(Path(__file__)),plan=sha(folder/'fit-plan.json'),weights=sha(file))
    save(folder/'fit.json',record)
    print('Completed MPS fit and checked independent CPU evaluator.',steps,'updates.')


if __name__=='__main__':
    fit(Path(sys.argv[1]))

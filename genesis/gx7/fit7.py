"""Fit a small correction to the root action logits. One fit, held-out games."""
from features7 import *
import torch
from torch import nn
from torch.nn import functional as F

SEED=712220
PLAN=dict(epochs=8,seed=SEED,batch=2048,lr=.0017,device='mps',fallback=False,
          selection='minimum validation CE across epochs, before opening the game test',
          gate='held-out CE below frozen base and top-1 accuracy at least equal on worker orders',
          training='one Yig-v2 seat per game. Original 35/7/7 grouped split. Four rotations.',
          objective='CE plus squared residual penalty. No change to value, recruitment or opponent.')
DIRECTIONS=np.asarray([[0,1,2,3,4],[0,4,1,2,3],[0,3,4,1,2],[0,2,3,4,1]])

def pack(rows,ix,labels,logits):
    # Each view of the same physical order occupies the same worker slot.
    members=[ix[labels[ix,7]==k] for k in range(4)]
    first=members[0]
    for k,p in enumerate(members):
        assert np.array_equal(labels[first,3:7],labels[p,3:7])
        assert np.array_equal(DIRECTIONS[k,labels[first,2]],labels[p,2])
    def combine(x):
        out=sum(x[idx][:,DIRECTIONS[k]] for k,idx in enumerate(members))*.25
        return out
    return first,combine

def metric(z,y):
    a=z-z.max(1,keepdims=True)
    ce=np.log(np.exp(a).sum(1))-a[np.arange(len(y)),y]
    return dict(n=len(y),ce=round(float(np.mean(ce)),6),accuracy=round(float(np.mean(z.argmax(1)==y)),6))


def train(out):
    from copy import deepcopy
    assert torch.backends.mps.is_available() and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    cache=out/'cache'
    rows=read(out/'examples.json')
    encoding=read(out/'encoded.json')
    assert encoding['examples']==sha(out/'examples.json')
    f=np.load(cache/'features.npy',mmap_mode='r')
    with np.load(cache/'examples.npz') as data:
        labels,logits=data['labels'],data['logits']
    part=np.array([r['split'] for r in rows])[labels[:,6]]
    tr,va,te=[np.flatnonzero(part==a) for a in ('train','valid','test')]
    assert [len(set(labels[ix,6])) for ix in (tr,va,te)]==[35,7,7]
    save(out/'plan.json',dict(**PLAN,script=sha(Path(__file__)),encoding=sha(out/'encoded.json')))
    t0=time.monotonic()
    ref=f[tr[::16]].astype('f4').reshape(-1,5*180)
    mu=ref.mean(0)
    inv=1./np.maximum(.10,ref.std(0))
    widths=5*180+5
    m=nn.Sequential(nn.Linear(widths,128),nn.SiLU(),nn.Dropout(.15),nn.Linear(128,64),
                    nn.SiLU(),nn.Linear(64,5)).to('mps')
    valid,pool=pack(rows,va,labels,logits)
    best=float('inf')
    opt=torch.optim.AdamW(m.parameters(),lr=PLAN['lr'],weight_decay=.025,foreach=False)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,PLAN['epochs'],eta_min=.00008)
    rng=np.random.default_rng(SEED)
    history=[]
    def device(x):
        return torch.from_numpy(x).to('mps')
    mean,invstd=device(mu),device(inv)
    logits_t=device(logits)
    def batch(ix):
        z=logits_t[device(np.asarray(ix,dtype='i4'))]
        x=device(f[ix].reshape(len(ix),-1)).float()
        x=((x-mean)*invstd).clamp(-5,5)
        centered=(z-z.mean(1,keepdims=True)).clamp(-6,6)
        return z,m(torch.cat([x,centered],1)).clamp(-4,4)
    @torch.no_grad()
    def predict(ix):
        m.eval()
        delta=np.zeros_like(logits)
        for j in range(0,len(ix),4096):
            b=ix[j:j+4096]
            delta[b]=batch(b)[1].cpu().numpy()
        return delta
    for epoch in range(PLAN['epochs']):
        m.train()
        idx=rng.permutation(tr)
        for j in range(0,len(idx),PLAN['batch']):
            b=idx[j:j+PLAN['batch']]
            opt.zero_grad(set_to_none=True)
            z,d=batch(b)
            target=device(labels[b,2].astype('int64'))
            loss=F.cross_entropy(z+d,target)+.009*d.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False)
            opt.step()
        sched.step()
        val=metric(pool(logits+predict(va)),labels[valid,2])
        history.append(dict(epoch=epoch+1,**val))
        if val['ce']<best:
            best=val['ce']
            chosen=epoch+1
            pars=deepcopy(m.state_dict())
    with torch.no_grad():
        m.load_state_dict({k:v.half().float() for k,v in pars.items()})
    payload={k:v.cpu().numpy().astype('f2') for k,v in m.state_dict().items()}
    payload['mean']=mu
    payload['inv']=inv
    np.savez_compressed(out/'policy.npz',**payload)
    test,combine=pack(rows,te,labels,logits)
    before=combine(logits)
    after=combine(logits+predict(te))
    y=labels[test,2]
    groups={}
    for k,mask in dict(all=test>=0,opening=labels[test,5]<=100,planters=labels[test,3]==1,
                       loaded=labels[test,4]==1,mid=(labels[test,5]>100)&(labels[test,5]<=250)).items():
        groups[k]=dict(before=metric(before[mask],y[mask]),after=metric(after[mask],y[mask]))
    per_game=[]
    for i in np.unique(labels[test,6]):
        a=labels[test,6]==i
        per_game.append(dict(id=rows[i]['id'],before=metric(before[a],y[a]),after=metric(after[a],y[a])))
    b,a=groups['all'].values()
    passed=a['ce']<b['ce'] and a['accuracy']>=b['accuracy']
    torch.mps.synchronize()
    result=dict(device=str(next(m.parameters()).device),parameters=sum(p.numel() for p in m.parameters()),
                seconds=round(time.monotonic()-t0,2),training_games=35,validation_games=7,test_games=7,
                chosen=chosen,history=history,groups=groups,per_game=per_game,passed=passed,
                weights=sha(out/'policy.npz'),plan=sha(out/'plan.json'))
    save(out/'fit.json',result)
    print('GPU fit:',passed,chosen,result['seconds'],groups)

if __name__=='__main__':
    train(Path(sys.argv[1]))

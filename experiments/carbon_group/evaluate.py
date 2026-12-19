"""Policy selection on full-episode Carbon returns. No learning from test maps."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
N, T = 64, 24
METHODS = ('grpo8','grpo4','grpo2','rloo4','enum4','win4','fit4')
SIZES = {'train':24,'test':16,'transfer':12}

def read_table(path,sizes=SIZES):
    games=[json.loads(line) for line in path.read_text().splitlines()]
    assert len(games)==8*sum(sizes.values())
    tables={s:np.full((n,2,4,3),np.nan) for s,n in sizes.items()}
    identities, prefixes, seeds = {}, {}, set()
    for r in games:
        split,i,seat,arm=(r[k] for k in ('split','index','seat','arm'))
        ref=(split,i)
        ident=(r['layout'],r['seed'],tuple(r['streams']),r['rival'])
        assert identities.setdefault(ref,ident)==ident
        assert r['rival']==(22 if split=='transfer' else 20)
        assert r['sid']==[[20,20],[20,21],[22,20],[22,21]][arm]
        prefix=prefixes.setdefault((ref,seat,arm//2),r['prefix'])
        assert prefix==r['prefix']
        assert r['turns']==299 or 'DONE' in r['status']
        diff=r['scores'][seat]-r['scores'][1-seat]
        assert r['margin']==diff
        u=np.sign(diff)
        if 'DONE' not in r['status']:
            assert r['cash']==r['scores']
            u=(u+np.tanh(diff/1500))/2
        assert abs(r['utility']-u)<1e-12
        tables[split][i,seat,arm]=(u,int(diff>0),diff)
        seeds.add(r['seed'])
    assert len(seeds)==len(identities)==len({val[0] for val in identities.values()})==sum(sizes.values())
    assert all(np.isfinite(x).all() for x in tables.values())
    return tables

def normalize(z):
    y=np.exp(z-np.max(z,axis=-1,keepdims=True))
    return y/y.sum(-1,keepdims=True)

def advantages(r,method):
    if method in ('fit4','win4','win8'):
        r=(r>0).astype(float)
    delta=r-r.mean(axis=-1,keepdims=True)
    if method=='rloo4':
        return delta*4/3
    std=np.sqrt((delta**2).mean(axis=-1,keepdims=True))
    a=delta/np.where(std>1e-12,std,1.)
    if method=='fit4':
        a*=np.where(r.sum(axis=-1,keepdims=True)==2,.705,1.515)
    return a

def train(table,name,lr):
    # Only this function updates the controller. Each path is a composite
    # action, with probability softmax(z)[path]. No access to held-out games.
    nmap=len(table)
    g=int(name[-1])
    b=8//g
    draws=[]
    maps=[]
    for i in range(N):
        r=np.random.default_rng(12201900+i)
        maps.append(np.concatenate([r.permutation(nmap) for _ in range(T*4//nmap)]))
        draws.append(r.random((T,4,2,8)))
    maps=np.asarray(maps)
    draws=np.asarray(draws)
    z=np.zeros((N,4))
    first=np.zeros_like(z)
    second=np.zeros_like(z)
    probs=[normalize(z)]
    zero=[]
    for step in range(T):
        p=probs[-1]
        row=maps[:,step*b:(step+1)*b]
        if name=='enum4':
            # One play per option on each map and seat. Exact within-context
            # policy gradient, including the policy's own probability weights.
            reward=table[row,:,:,0]
            baseline=(reward*p[:,None,None,:]).sum(-1,keepdims=True)
            grad=(p[:,None,None,:]*(reward-baseline)).mean(axis=(1,2))
        else:
            u=draws[:,step,:b,:,:g]
            a=(u[...,None]>=p.cumsum(-1)[:,None,None,None,:3]).sum(-1)
            reward=table[row[:,:,None,None],np.arange(2)[None,None,:,None],a,0]
            adv=advantages(reward,name)
            # Categorical score gradient, averaged by group then context.
            grad=((np.eye(4)[a]-p[:,None,None,None,:])*adv[...,None]).mean(axis=(1,2,3))
        metric=reward>0 if name in ('win4','win8','fit4') else reward
        zero.append((metric.max(axis=-1)==metric.min(axis=-1)).mean())
        first=.9*first+.1*grad
        second=.999*second+.001*grad**2
        z+=lr*(first/(1-.9**(step+1)))/(np.sqrt(second/(1-.999**(step+1)))+1e-8)
        probs.append(normalize(z))
    return np.stack(probs,axis=1),float(np.mean(zero))

def interval(d,unit=1):
    # d contains [training seed,map,metric] after averaging seats.
    r=np.random.default_rng(5591)
    a=r.integers(len(d),size=(4000,len(d)))
    b=r.integers(d.shape[1],size=(4000,d.shape[1]))
    x=d[a[:,:,None],b[:,None,:],unit].mean(axis=(1,2))
    return np.quantile(x,[.025,.975]).tolist()

def main():
    data=read_table(ROOT/'games.jsonl')
    matrix={k:t.mean(axis=1) for k,t in data.items()}
    train_u=matrix['train'][:,:,0].mean(axis=0)
    threshold=float((train_u.max()+train_u.mean())/2)
    info={'arm_means':{k:x.mean(axis=0).tolist() for k,x in matrix.items()},
          'training_halfway':threshold,'methods':{}}
    curves=[]
    for lr in [.1,.3,1.]:
        ref={}
        for name in METHODS:
            policy,zero=train(data['train'],name,lr)
            track=policy@train_u
            hits=track>=threshold
            at=np.where(hits.any(axis=1),hits.argmax(axis=1),T+1)
            res={'hit':int((at<=T).sum()),'capped_mean_games':float(at.mean()*16),
                 'median_games':float(np.median(at)*16),'zero_fraction':zero,
                 'final_probabilities':policy[:,-1].mean(axis=0).tolist()}
            for split,x in matrix.items():
                score=np.einsum('sta,mac->stmc',policy,x)
                final=score[:,-1]
                res[split]=dict(mean=final.mean(axis=(0,1)).tolist(),
                     delta_vs_uniform=(final-x.mean(axis=1)).mean(axis=(0,1)).tolist(),
                     u_ci_vs_uniform=interval(final-x.mean(axis=1),0),
                     u_ci_vs_20=interval(final-x[:,0],0))
                if name=='grpo8':
                    ref[split]=final
                else:
                    res[split]['u_ci_vs_grpo8']=interval(final-ref[split],0)
                for step,(u,w,d) in enumerate(score.mean(axis=(0,2))):
                    curves.append((lr,name,split,step,16*step,u,w,d))
            info['methods'][f'{lr}/{name}']=res
    (ROOT/'results.json').write_text(json.dumps(info,indent=2)+'\n')
    with (ROOT/'curves.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('lr','method','split','updates','logical_games','U','win_rate','margin'))
        w.writerows(curves)
    for k,v in info['arm_means'].items():print(k,np.round(v,3))
    for k,r in info['methods'].items():
        print(k,r['hit'],r['capped_mean_games'],*[np.round(r[s]['mean'],3) for s in data])
if __name__=='__main__':main()

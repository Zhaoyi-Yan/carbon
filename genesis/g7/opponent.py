"""G7 observer. All inputs come from the observing seat at or before the current turn."""
import numpy as np

_g7i=np.arange(225)
_g7r,_g7c=divmod(_g7i,15)
_G7STEP=np.stack([((_g7r+r)%15)*15+(_g7c+c)%15 for r,c in
                  [(0,0),(-1,0),(0,1),(1,0),(0,-1)]],1)
_G7D=sum(np.minimum(d,15-d) for d in
         [np.abs(u[:,None]-u) for u in (_g7r,_g7c)])
_G7A=np.arange(5)[None,:]


def _g7prob(z):
    p=np.exp(z-z.max(-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)


class _G7Memory:
    def __init__(self):
        self.key=None
        self.prev={}
        self.h=np.zeros((12,16),np.float32)

    def features(self,players,s,t,carbon,known,logs):
        if self.key!=(s,t-1) or t==0:
            self.h.fill(0)
            self.prev={}
        self.key=(s,t)
        cash,bases,workers,forest=players[s]
        other,homes,rivals,trees=players[1-s]
        n=len(workers)
        p=np.array([v[0] for v in workers.values()],int)
        dest=_G7STEP[p]
        cargo=np.array([v[1] for v in workers.values()],float)
        col=np.array([v[2]=='COLLECTOR' for v in workers.values()],bool)
        prob=_g7prob(logs)
        seen=np.full(11,11,int)
        seen[10]=10
        last=np.full(n,-1,int)
        gain=np.zeros(n)
        like=np.zeros(n)
        run=np.zeros(n)
        prev={}
        for i,w in enumerate(workers):
            if w in self.prev:
                j,q,b,pr,h=self.prev[w]
                seen[i]=j
                a=np.flatnonzero(_G7STEP[q]==p[i])
                if len(a):
                    last[i]=a[0]
                    like[i]=pr[a[0]]
                    gain[i]=np.clip((cargo[i]-b)/30,-1,2)
                    if q==p[i]:
                        run[i]=min(h+1,6)
            prev[w]=(i,p[i],cargo[i],prob[i],run[i])
        self.prev=prev
        dist=_G7D[:,list(bases.values())].min(1)
        away=_G7D[:,list(homes.values())].min(1)
        occ=np.zeros(225)
        occ[p]=1
        tree=np.zeros(225)
        age=np.zeros(225)
        for u,f in ((1,forest),(-1,trees)):
            for q,a in f.values():
                tree[q]=u
                age[q]=a/50
        amount=np.asarray(carbon).reshape(-1)/60
        visible=np.asarray(known).reshape(-1)
        enemy=np.full(225,999.)
        prey=np.zeros(225)
        for q,b,k in rivals.values():
            if k=='COLLECTOR':
                enemy[q]=b
            prey[q]=min(2,b/80) if k=='COLLECTOR' else .35
        close=_G7STEP[dest]
        threat=enemy[close].min(2)
        hit=prey[close].max(2)
        danger=(threat<=cargo[:,None])|((~col[:,None])&(threat<999))
        back=dist[p,None]-dist[dest]
        same=(_G7A==last[:,None])
        rev=(_G7A==((last[:,None]+1)%4+1))&(last[:,None]>0)
        stay=_G7A==0
        context=np.stack([col,cargo/100,dist[p]/7,away[p]/7,last==-1,last==0,like,
                          gain,run/4,prob.max(1),prob[:,0],(prob*back).sum(1),danger[:,0],
                          hit[:,0],tree[p],amount[p],visible[p],dist[p]==0,
                          np.full(n,t/299),np.full(n,min(cash/150,1.)),
                          np.full(n,np.clip((cash-other)/800,-1,1)),
                          np.full(n,(len(forest)-len(trees))/8)],1)
        team=np.zeros((11,context.shape[1]),np.float32)
        if n:
            team[:n]=context
            team[10]=context.mean(0)
        f=[np.clip((logs-logs.max(1,keepdims=True))/5,-3,0),prob,
           prob==prob.max(1,keepdims=True),stay,same,rev,back,dist[dest]==0,
           away[p,None]-away[dest],away[dest]==0,tree[dest],age[dest],occ[dest],
           amount[dest],visible[dest],amount[close[:,:,1:]].sum(2)/3,
           danger,(threat<999)&(~danger),hit,prey[dest],enemy[dest]<999,
           col[:,None],cargo[:,None]/100,dist[p,None]/7,away[p,None]/7,
           gain[:,None],run[:,None]/4,like[:,None],t/299,
           np.clip((299-t-dist[p,None])/6,-1,1),min(1,cash/100),
           (p[:,None]==dest)&(dist[p,None]==0)]
        return np.stack(np.broadcast_arrays(*f),2).astype(np.float32),team,seen


def _g7infer(params,f,x,links,history):
    # PyTorch GRU gates use reset/update/new order. Row 11 is always zero.
    wi,bi,wh,bh,w,b,v,c,u,d=params
    h=history[links]
    r,z,n=np.split(x@wi.T+bi,3,-1)
    rr,zz,nn=np.split(h@wh.T+bh,3,-1)
    sig=lambda a:1/(1+np.exp(-np.clip(a,-40,40)))
    candidate=np.tanh(n+sig(r+rr)*nn)
    new=candidate+sig(z+zz)*(h-candidate)
    context=np.concatenate([new[:len(f)],np.broadcast_to(new[10],(len(f),16))],-1)
    k=f.shape[-1]
    a=f@w[:,:k].T+(context@w[:,k:].T+b)[:,None]
    a=(a*sig(a))@v.T+c
    return ((a*sig(a))@u.T+d)[...,0],new

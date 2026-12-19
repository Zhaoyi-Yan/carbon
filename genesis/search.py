"""Joint proposals and simultaneous reply features. Bundled after policy.py."""
import math
import numpy as np
import torch

if 'History' not in globals():
    from policy import History, MOVES, HIRES, DST, DIST, load_net


@torch.inference_mode()
def root(net, tracker, view, cfg):
    # Both estimates use ONLY the acting seat's information. Rotate x, then flip.
    x = torch.from_numpy(np.stack([tracker.encode(view,s,cfg) for s in range(2)]))
    images = [x.rot90(k, (-2,-1)) for k in range(4)]
    logits, values = net(torch.cat(images+[z.flip(-1) for z in images]))
    restored = []
    for j, pi in enumerate(logits.chunk(8)):
        if j>=4:
            pi=pi.flip(-1)[:, [0,1,4,3,2,5,6,7]]
        k=j%4
        restored.append(pi.rot90(-k, (-2,-1))[:, [0]+[1+(i-k)%4 for i in range(4)]+[5,6,7]])
    p=torch.stack(restored).mean(0).numpy().reshape(2,8,225)
    return p, values.reshape(8,2,3).mean(0).numpy()


def propose(view, tracker, cfg, side, logits, n, rng):
    """First plan maximizes local prior greedily. Others perturb the joint choice."""
    p=view['players'][side]
    workers=list(p[2].values())
    m=len(workers)
    q=np.asarray([w[0] for w in workers],dtype=int)
    bases=np.asarray(list(p[1].values()))
    left=cfg['episodeSteps']-1-view['step']
    loc=tracker.distances[side]
    scores=logits[:5,q].T.copy()
    for j,(pos,load,kind) in enumerate(workers):
        if kind=='COLLECTOR':
            scores[j,tracker.distances[1-side][DST[pos]]==0]-=30
            if load>0 and left<=loc[pos]+1:
                scores[j]-=12*(loc[DST[pos]]>=loc[pos])
    # Higher-priority deliveries reserve destinations first.
    sequence=sorted(range(m),key=lambda j:-workers[j][1])
    noise=rng.gumbel(size=(n,m+2,5))
    noise[0]=0
    rows=np.arange(n)
    occupied=np.zeros((n,225),bool)
    actions=np.zeros((n,12),np.int8)
    prior=np.zeros(n)
    invalid=np.zeros(n,bool)
    temp=(.38+.68*(np.arange(n)%8)/7)[:,None]
    for j in sequence:
        dest=DST[q[j]]
        choices=scores[j]+temp*noise[:,j]
        choices[occupied[:,dest]]=-1e6
        best=choices.argmax(1)
        invalid |= occupied[rows,dest[best]]
        occupied[rows,dest[best]]=True
        actions[:,j]=best
        prior+=scores[j,best]
    available=np.full(n,p[0],float)
    count=np.full(n,m)
    for h,b in enumerate(bases):
        scores=logits[5:,b]
        pick=(scores+temp*noise[:,m+h,:3]).argmax(1)
        costs=np.choose(pick,[0,cfg['recCollectorCost'],cfg['recPlanterCost']])
        pick[(count>=cfg['workerLimit']) | (available<costs) | occupied[:,b] | (left<=4)]=0
        available-=costs*(pick!=0)
        count+=pick!=0
        actions[:,10+h]=pick
        prior+=scores[pick]
    if invalid.any():
        valid=np.flatnonzero(~invalid)
        if not len(valid):
            return np.zeros_like(actions),np.zeros_like(prior)
        actions[invalid]=actions[valid[0]]
        prior[invalid]=prior[valid[0]]
    return actions, prior-prior.max()


def describe(team, actions):
    bases=list(team[1].values())
    workers=list(team[2].values())
    n=len(workers)
    q=np.array([w[0] for w in workers]+bases)
    move=actions[:,list(range(n))+[10,11]]
    dest=DST[q,move]
    dest[:,n:]=bases
    active=np.ones_like(dest,bool)
    active[:,n:]=move[:,n:]!=0
    planter=np.broadcast_to(np.array([w[2]=='PLANTER' for w in workers]+[False,False]),dest.shape).copy()
    planter[:,n:]=move[:,n:]==2
    load=np.broadcast_to(np.array([w[1] for w in workers]+[0.,0.]),dest.shape)
    return q,dest,active,planter,load,move


def pair_features(view, tracker, cfg, plans, replies, prior, pred):
    """Cartesian product without a 225-cell board copy per pair."""
    side=view['player']
    pl=view['players']
    left=cfg['episodeSteps']-1-view['step']
    a,b=len(plans),len(replies)
    sides=[describe(pl[side],plans),describe(pl[1-side],replies)]
    tree=np.zeros(225)
    for s,p in enumerate(pl):
        for cell,age in p[3].values():
            tree[cell]=(1 if s==side else -1)*(51-age)/50
    fs=[]
    def add(z):
        fs.append(np.broadcast_to(z,(a,b)))
    add(prior[:,None]/5)
    add(min(1,left/40))
    add(min(1,left/10))
    add(np.tanh((pl[side][0]-pl[1-side][0])/800))
    add(np.tanh((pred[side,1]-pred[1-side,1])/2))
    for i in (0,1):
        s=side^i
        q,dest,active,plant,load,move=sides[i]
        _,od,oa,op,ol,_=sides[1-i]
        dist=tracker.distances[s]
        # At most one friendly occupant per square. Encode empty, planter, or carbon load.
        lookup=np.full((len(od),225),-2.)
        rr,jj=np.nonzero(oa)
        lookup[rr,od[rr,jj]]=np.where(op[rr,jj],-1,ol[rr,jj])
        enemy=lookup[:,dest]                    # response x plan x unit
        hit=(enemy!=-2) & active
        lost=hit & (plant | ((enemy>=0)&(enemy<=load)))
        win=hit & ~lost
        survive=active & ~lost
        taken=np.maximum(enemy,0)*win
        cargo=(load+taken)*survive
        bank=(dist[dest]==0)&~plant
        remaining=cargo*(~bank)
        still=(move==0)&(dist[dest]>0)
        owns=tree[dest]*(1-2*i)
        market=cfg['plantCost']
        if pl[s][3]:
            alive=sum(age<cfg['treeLifespan'] for p in pl for _,age in p[3].values())
            market+=cfg['plantCostInflationRatio']*cfg['plantCostInflationBase']**alive
        balance=(pl[s][0] - (move[:,-2:]==1).sum(1)*cfg['recCollectorCost']
                 - (move[:,-2:]==2).sum(1)*cfg['recPlanterCost'])
        seize=survive & still & plant & (owns<0) & (balance[:,None]>=cfg['seizeCost'])
        grow=survive & still & plant & (owns==0) & (balance[:,None]>=market)
        collect=survive & still & ~plant & (owns==0)
        near=tracker.c[DST[dest,1:]].sum(-1)
        def feature(z):
            v=np.asarray(z).sum(-1)
            if v.ndim==1:
                v=v[None,:]
            add(v.T if i==0 else v)
        feature(lost & ~plant)
        feature(lost & plant)
        feature(lost*load/100)
        feature(taken/100)
        feature(bank*cargo/100)
        feature(remaining/100)
        feature(remaining*(dist[q]-dist[dest])/100)
        feature(remaining*(dist[dest]>left-1)/100)
        feature(collect*tracker.c[dest]/100)
        feature(survive*(~plant)*(~still)*tracker.c[dest]/100)
        feature(grow)
        feature(grow*min(market,500)/100)
        feature(grow*near/300)
        feature(seize*(-owns))
        feature((owns<0)*remaining/100)
        feature((owns<0)*survive*plant)
        feature(move[:,-2:]==1)
        feature(move[:,-2:]==2)
        feature(survive*plant*near/300)
        feature(survive*(dist[dest]<=2)*~plant)
    return np.stack(fs,-1).astype(np.float32)


def proposals(net, tracker, view, cfg, n, m):
    side=view['player']
    seed=31000+view['step']*7+side
    pi, pred=root(net,tracker,view,cfg)
    plans, prior=propose(view,tracker,cfg,side,pi[side],n,np.random.default_rng(seed))
    replies,_=propose(view,tracker,cfg,side^1,pi[side^1],m,np.random.default_rng(seed+11))
    return plans,replies,prior,pair_features(view,tracker,cfg,plans,replies,prior,pred)


def choose(features, prior, weights, penalty):
    if weights is None:
        return 0
    h=np.maximum(features@weights['w1']+weights['b1'],0)
    scores=(h@weights['w2']+weights['b2'])[...,0]
    return int(np.argmax(scores.mean(1)+penalty*prior))


def commands(team, a):
    out={}
    for j,uid in enumerate(team[2]):
        if a[j]:
            out[uid]=MOVES[a[j]]
    for j,uid in enumerate(team[1]):
        if a[j+10]:
            out[uid]=HIRES[a[j+10]]
    return out

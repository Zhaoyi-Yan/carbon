"""G3: three further moves of retreat after every sampled simultaneous reply."""
# Imported for offline diagnostics, inlined in the standalone agent.
if 'History' not in globals():
    from search import root, propose, describe, pair_features
    from policy import np, DST, DIST


def escape_costs(view,tracker,cfg,replies):
    """Per carrier and destination, minimize exposure over routes then average over replies.

    Enemies are free to change direction on later turns. Reachability is an
    upper bound, not an assertion that a rival will choose its best intercept.
    """
    side=view['player']
    mine,rival=view['players'][side],view['players'][1-side]
    _,pos,used,tree,load,_=describe(rival,replies)
    home=tracker.distances[side]
    away=tracker.distances[side^1]
    # A collector back at its base leaves empty.
    other_load=np.where(away[pos]==0,0,load)
    mobile=used & ~tree
    # Cache the full toroidal distance field across all carriers on this step.
    fields=DIST[pos].astype(np.int8)
    end=cfg['episodeSteps']-1-view['step']
    slots=len(mine[2])
    charges=np.zeros((slots,5),np.float32)
    for slot,(q,c,role) in enumerate(mine[2].values()):
        if role!='COLLECTOR' or c<5:
            continue
        possible=mobile & (other_load<=c)
        reach=np.where(possible[:,:,None],fields,30).min(axis=1)
        # New hires can start chasing next turn; include as a potential threat.
        if rival[0]>=cfg['recCollectorCost'] and len(rival[2])<cfg['workerLimit']:
            reach=np.minimum(reach,away.astype(np.int8)+1)
        depth=min(3,end-1)
        future=np.zeros_like(reach,dtype=np.float32)
        # At d=0 the first enemy move is fixed. At d=1..3 consider every
        # toroidal next move and every reachable interception, including stay.
        for d in range(depth,-1,-1):
            if d<depth:
                future=future[:,DST].min(axis=2)
            risk=(reach<=d)
            future=np.where(home==0,0.,future)
            future=np.where(risk,1. if d==0 else (.65**d),future)
            if d==0:
                continue
            # A late detour which misses the game deadline has no bank value.
            future=np.maximum(future,((home>end-1-d)*(.65**d)).astype(np.float32))
        dest=DST[q]
        loss=future[:,dest].mean(0)
        # Always cover unsampled adversarial first moves, even a rare ambush.
        danger=np.zeros(5,bool)
        for p,v,kind in rival[2].values():
            if kind=='COLLECTOR' and v<=c:
                danger |= DIST[p,dest]<=1
        if len(rival[2])<cfg['workerLimit'] and rival[0]>=cfg['recCollectorCost']:
            danger |= away[dest]==0
        loss=.62*loss+.38*danger
        loss=np.maximum(loss,home[dest]>end-1)
        charges[slot]=min(c+25,400)*loss
    return charges


def guarded_proposals(net,tracker,view,cfg,n,m):
    s=view['player']
    seed=31000+view['step']*7+s
    pi,pred=root(net,tracker,view,cfg)
    replies,_=propose(view,tracker,cfg,1-s,pi[1-s],m,np.random.default_rng(seed+11))
    costs=escape_costs(view,tracker,cfg,replies)
    # Adjust both proposal coverage and final ranking. Bound the logit
    # correction so even disputed routes can enter the candidate pool.
    for j,(p,c,role) in enumerate(view['players'][s][2].values()):
        if role=='COLLECTOR' and c>=5:
            pi[s,:5,p]-=np.minimum(6.,(costs[j]-costs[j].min())/15.)
    plans,prior=propose(view,tracker,cfg,s,pi[s],n,np.random.default_rng(seed))
    features=pair_features(view,tracker,cfg,plans,replies,prior,pred)
    travel=costs[np.arange(len(costs)),plans[:,:len(costs)]].sum(1)
    return plans,replies,prior-(travel-travel.min())/12,features

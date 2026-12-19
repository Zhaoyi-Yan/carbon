"""Opponent-independent joint planning on partial information, no opponent weights."""
_MEMORY=None
_LAST_ENEMY=None
_TRACE={'calls':0,'nodes':0,'depth':0,'switches':0,'cuts':0}


def _repeat(board,n):
    return tuple(np.repeat(x,n,axis=0) for x in board)


def _slice(board,idx):
    return tuple(x[idx] for x in board)


def _taken(scores,masks,actions):
    # Regret to the best action in each conditional distribution.
    chosen=np.take_along_axis(scores,actions[:,:,None].astype(int),axis=2)[:,:,0]
    return (np.where(masks,scores,-1e6).max(2)-chosen).sum(1)


def _candidates(board,scores,count,rng):
    # One greedy joint plan and targeted one-unit deviations, followed by
    # correlated plans drawn from the same policy with independent noise.
    batch=_repeat(board,count)
    repeated=np.repeat(scores,count,axis=0)
    greedy,mask=select(board,scores)
    valid=mask[0].copy()
    valid[np.arange(12),greedy[0]]=False
    best=np.where(mask,scores,-1e5).max(2)
    regret=best[0,:,None]-scores[0]
    order=np.argsort(np.where(valid,regret,1.e6).ravel(),kind='stable')
    idx=order[:min(int(valid.sum()),count//2)]
    idx=idx[regret.ravel()[idx]<10.]
    noise=rng.gumbel(size=repeated.shape)*np.linspace(.32,1.3,count)[:,None,None]
    noise[:len(idx)+1]=0.
    noise[np.arange(1,len(idx)+1),idx//5,idx%5]=100.
    choices,allowed=select(batch,repeated+noise)
    priors=_taken(repeated,allowed,choices)
    _,unique=np.unique(choices,axis=0,return_index=True)
    keep=np.sort(unique)
    return choices[keep],priors[keep]


def _replies(board,scores,count,rng):
    q,k,c,homes,cash,trees=board
    n=count
    original=np.repeat(scores,n,axis=0)
    # Include replies that deliberately challenge the square of a loaded
    # carrier or a planter rather than changing a distant unit.
    pressure=np.zeros(225,'f')
    for p,role,load in zip(q[0,1],k[0,1],c[0,1]):
        if role==2 or load>10:
            value=3.5 if role==2 else min(7.,1.8+load/35)
            pressure[p]=max(pressure[p],value)
            pressure[STEP[p,1:]]=np.maximum(pressure[STEP[p,1:]],.58*value)
    noise=rng.gumbel(size=original.shape)*.85
    noise[0]=0.
    for j in range(10):
        if k[0,0,j]==1 and c[0,0,j]<8:
            noise[1:3,j]+=pressure[STEP[q[0,0,j]]]
    if n>1:
        noise[1:2,10:]=0
    a,_=select(_repeat(board,n),original+noise)
    # Keep sample multiplicity when estimating the response distribution.
    return a


def _utility(board,carbon,t):
    q,k,c,homes,cash,tree=board
    left=299-t
    margin=cash[:,0]-cash[:,1]
    if left<=0:
        return margin
    n=len(q)
    d,hd,w,cols,counts,_=indicators(board,t)
    # Economic value is not double counted at terminal. Capture the lifespan
    # and overlap of adjacent trees and approximate which workers can deliver.
    value=cash.copy()
    near=np.zeros_like(tree)
    i,p=np.nonzero((tree!=0)&(np.abs(tree)<50))
    neighbours=STEP[p,1:]
    np.add.at(near,(i[:,None],neighbours),1)
    life=np.minimum(left,50-np.abs(tree[i,p]))
    share=near[i[:,None],neighbours]
    recovered=(1-(1-.0375*share)**life[:,None])/share
    reserve=(carbon[i[:,None],neighbours]*recovered).sum(1)
    owner=(tree[i,p]<0).astype(int)
    invader=(k[i,1-owner]==2)&(DIST[p[:,None],q[i,1-owner]]<=2)
    reserve*=np.where(invader.any(1),.54,1.19 if t<50 else 1.03)
    np.add.at(value,(i,owner),reserve)
    for s in (0,1):
        other=1-s
        live=k[:,s]==1
        carriers=c[:,s]
        dh=hd[:,s]
        attackers=(k[:,other]==1)
        threshold=np.full((n,225),INF,'f')
        i,j=np.nonzero(attackers)
        np.minimum.at(threshold,(i[:,None],STEP[q[i,other,j]]),c[i,other,j,None])
        danger=threshold[np.arange(n)[:,None,None],STEP[q[:,s]]]<=carriers[:,:,None]
        retreat=(d[:,s][np.arange(n)[:,None,None],STEP[q[:,s]]]<dh[:,:,None])&~danger
        unsafe=danger[:,:,0]&~retreat.any(2)
        cargo=carriers*(.97**dh)*(dh<=left)
        value[:,s]+=(cargo*np.where(danger.all(2),.15,np.where(unsafe,.53,.94))).sum(1)
        almost_empty=np.maximum(.0,1-carriers/50)*live
        local=carbon[np.arange(n)[:,None],q[:,s]]
        value[:,s]+=.30*(almost_empty*local*(dh<left)).sum(1)
        labor=np.minimum(4,cols[:,s])*57+np.maximum(0,cols[:,s]-4)*40
        # Distinguish a productive first planter, a second scouting a
        # different depot and a surplus hire. Discount isolated trapped units.
        gardeners=w[:,s]-cols[:,s]
        labor+=(gardeners>0)*(65 if t<55 else 46)+(gardeners>=2)*(53 if t<50 else 31)
        labor+=(gardeners>=3)*(19 if t<40 else 9)
        exposed=(k[:,s]==2)&(threshold[np.arange(n)[:,None],q[:,s]]<INF)
        labor-=exposed.sum(1)*21
        value[:,s]+=labor*min(1.,left/48)
        # Access to low-cost expansion is valuable early when cash is tight.
        value[:,s]+=np.minimum(60.,cash[:,s])*.34*(w[:,s]<7)*min(1.,left/45)
        planted=(tree>0 if s==0 else tree<0)
        pressure=planted[np.arange(n)[:,None,None],RING[q[:,other]]].sum(2)
        value[:,s]+=.14*(pressure*c[:,other]).sum(1)*min(1.,left/3)
    return value[:,0]-value[:,1]


def _paired(values,m):
    matrix=values.reshape(-1,m)
    rel=matrix-matrix[0]
    # First reply is greedy. Others include an interception stress test.
    return .32*rel[:,0]+.53*rel.mean(1)+.15*rel.min(1)


def _uncertain_maps(board,carbon,confidence,t,m,rng):
    # Samples are common across plans. Initial deposits are mirror-symmetric.
    # Previously observed cells retain their estimated current amount.
    quadrant=np.minimum(Y,14-Y)*8+np.minimum(X,14-X)
    draws=rng.random((m,64))[:,quadrant]
    rich=draws<.45
    conditional=np.minimum(100.,(1+42*draws/.45)*1.03**min(180,t))
    mean=min(44.,9.6*1.03**min(t,180))
    sample=rich*conditional*np.minimum(1.,carbon/max(.1,mean))
    worlds=np.where(confidence>.01,carbon,sample)
    worlds[0]=carbon[0]
    return worlds


def _tactics(b,scores,t):
    # Give search explicit alternatives for recovering contested trees and
    # for screening loaded workers. Only public locations are used here.
    q,k,c,homes,cash,tree=b
    d,hd,w,cols,nt,cost=indicators(b,t)
    for i in range(len(q)):
        unsafe=np.full(225,INF)
        for pos,kind,load in zip(q[i,1],k[i,1],c[i,1]):
            if kind==1:
                unsafe[STEP[pos]]=np.minimum(unsafe[STEP[pos]],load)
        targets=np.flatnonzero((tree[i]<0)&(tree[i]>-43))
        threats=np.where((k[i,1]==2)|((k[i,1]==1)&(c[i,1]>25)))[0]
        pressure=0.
        for j,(pos,kind,load) in enumerate(zip(q[i,0],k[i,0],c[i,0])):
            if kind==0:
                continue
            dest=STEP[pos]
            s=scores[i,j]
            if kind==2:
                s[unsafe[dest]<INF]-=3.
                if len(targets) and cash[i,0]>=20:
                    viable=targets[unsafe[targets]>=INF]
                    if len(viable):
                        distance=DIST[dest[:,None],viable]
                        weight=(-tree[i,viable])/38.
                        approach=(distance+weight).min(1)
                        s+=1.6*np.clip(approach[0]-approach,-1.,1.)
                        if tree[i,pos]<0 and unsafe[pos]>=INF:
                            s[0]+=5.
                            pressure+=20.
                        elif approach.min()<2.5:
                            pressure+=20.
                if tree[i,pos]==0 and cost[i]<=cash[i,0] and s[0]>=s.max()-1.:
                    pressure+=cost[i]
            elif load>5:
                # Check the availability of a second escape before stepping.
                risk=unsafe[STEP[dest]]<=load
                s-=(risk.sum(1)>=4)*(d[i,0,dest]>0)*min(3.,load/45)
                s-=(unsafe[dest]<=load)*min(4.,load/20.)
            elif len(threats):
                other=q[i,1,threats]
                dd=DIST[dest[:,None],other]
                reach=(1./(dd+1)).max(1)
                s+=4.*(reach-reach[0])
                s+=(dd==0).any(1)*1.2
        # Rollout proposals retain the option to spend on a seizure instead
        # of using the last 30 on a recruit.
        if cols[i,0]>=2 and pressure>0 and cash[i,0]<30+pressure:
            scores[i,10:,1:3]-=4.5
        if cols[i,0]>=2 and w[i,0]==cols[i,0] and t<250:
            scores[i,10:,2]+=2.5
        if cols[i,0]<2:
            scores[i,10:,1]+=3.
            scores[i,10:,2]-=3.


def _plan(board,belief,t,start,rng):
    carbon,conf,prev=belief
    both=twin(board)
    x,prior,g=encode(both,(np.repeat(carbon,2,axis=0),np.repeat(conf,2,axis=0),
                           np.concatenate([prev,_LAST_ENEMY])),t)
    scores=prior+actor(x,g)
    _tactics(both,scores,t)
    _expand(both,belief,scores,t)
    plans,loss=_candidates(board,scores[:1],64,rng)
    if len(plans)==1:
        return plans[0]
    left=299-t
    replies=_replies(flip(board),scores[1:],20,rng)
    m=len(replies)
    n=len(plans)*m
    root=_repeat(board,n)
    a=np.empty((n,2,12),np.int8)
    a[:,0]=np.repeat(plans,m,axis=0)
    a[:,1]=np.tile(replies,(len(plans),1))
    worlds=_uncertain_maps(board,carbon,conf,t,m,rng)
    current,est=advance(root,np.tile(worlds,(len(plans),1)),a)
    assumed=np.repeat(carbon,n,axis=0)
    knowledge=np.repeat(conf,n,axis=0)
    _TRACE['nodes']+=n
    first=_paired(_utility(current,est,t+1),m)
    ids=np.arange(len(plans))
    depth=1
    score=first.copy()
    worst=.035
    sums=np.zeros(len(plans))
    weights=0.
    while depth<min(12,left):
        if time.perf_counter()-start+1.7*worst>.62:
            _TRACE['cuts']+=1
            break
        tick=time.perf_counter()
        cap=12 if depth==1 else 7 if depth<=3 else 4
        keep=np.r_[0,1+np.argsort(-score[1:]+8*loss[ids[1:]],kind='stable')[:cap-1]]
        chosen=(keep[:,None]*m+np.arange(m)).ravel()
        ids=ids[keep]
        current=_slice(current,chosen)
        root=_slice(root,chosen)
        est=est[chosen]
        count=len(est)
        hist=np.zeros((count*2,225),'f')
        for s in (0,1):
            i,j=np.nonzero(root[1][:,s])
            hist[i+s*count,root[0][i,s,j]]=1.
        pair=twin(current)
        # A rollout can act on sampled carbon only after that square is
        # observed. Each side carries a separate simulated observation history.
        if depth==1:
            assumed=np.tile(assumed[chosen],(2,1))
            knowledge=np.tile(knowledge[chosen],(2,1))
        else:
            ix=np.r_[chosen,chosen+old_count]
            assumed=old_assumed[ix]
            knowledge=old_knowledge[ix]
        old_count=count
        revealed=visible(pair)
        knowledge[revealed]=1.
        assumed=np.where(knowledge>.01,np.tile(est,(2,1)),assumed)
        old_assumed,old_knowledge=assumed,knowledge
        x,p,g=encode(pair,(assumed,knowledge,hist),t+depth)
        value=critic(g)
        # Common random numbers per reply across all candidate continuations.
        noise=rng.gumbel(size=(2,m,12,5))*.51
        noise[:,0]=0
        perturb=np.tile(noise[:,None],(1,len(ids),1,1,1)).reshape(-1,12,5)
        nxt,_=select(pair,p+actor(x,g)+perturb)
        orders=np.stack(np.split(nxt,2),axis=1)
        root=current
        current,est=advance(root,est,orders)
        depth+=1
        _TRACE['nodes']+=count
        v=_utility(current,est,t+depth)
        if depth<left:
            v+=.5*120*(value[:count]-value[count:])*.4
        score=_paired(v,m)
        sums[ids]+=score*depth
        weights+=depth
        worst=max(worst,time.perf_counter()-tick)
    _TRACE['depth']+=depth
    if depth==left:
        final=score
    elif weights:
        final=.14*first[ids]+.55*sums[ids]/weights+.31*score-8.*loss[ids]
    else:
        final=first[ids]-8*loss[ids]
    win=int(final.argmax())
    if win and final[win]>(0. if left==depth else 7.):
        _TRACE['switches']+=1
        return plans[ids[win]]
    return plans[0]


def agent(observation,configuration):
    global _MEMORY,_LAST_ENEMY
    start=time.perf_counter()
    t=observation['step']
    if _MEMORY is None or t==0:
        _MEMORY=Memory(1)
        _LAST_ENEMY=np.zeros((1,225),'f')
        for key in _TRACE:
            _TRACE[key]=0
    _TRACE['calls']+=1
    b=view_from_observation(observation)
    seen=_MEMORY.see(b,np.array([observation['carbon']],dtype='f'),t)
    rng=np.random.default_rng(2117+7*t+observation['player'])
    pick=_plan(b,seen,t,start,rng)
    _MEMORY.remember(b)
    _LAST_ENEMY.fill(0)
    _LAST_ENEMY[0,b[0][0,1,b[1][0,1]>0]]=1.
    return commands(observation['players'][observation['player']],pick)

"""Predict exposed carriers using public movement, home alignment and ally congestion."""
def _af_rows(players, side, step, previous):
    keys, base = _ct_rows(players,side,step,previous)
    if not keys:
        return keys,base
    own, other = players[side],players[1-side]
    pos = np.array([own[2][k][0] for k in keys])
    prev_workers = previous[side][2] if previous else {}
    last = np.array([prev_workers.get(k,[p])[0] for k,p in zip(keys,pos)])
    next_cells = _CT_STEP[pos]
    prior_dir = (_CT_STEP[last]==pos[:,None]).argmax(1)
    columns = []
    def add(v):
        columns.append(np.broadcast_to(v,next_cells.shape))
    add(np.arange(5)==prior_dir[:,None])
    add((last==pos)[:,None])
    delta = _CT_DIST[next_cells][:,:,list(own[1].values())]
    for homes in (delta.min(2),delta.max(2)):
        add(homes/15)
        add(homes-homes[:,:1])
    for team,old in ((own,prev_workers),(other,previous[1-side][2] if previous else {})):
        units = list(team[2].items())
        if units:
            source = np.array([v[0] for k,v in units])
            past = np.array([old.get(k,[p])[0] for (k,_),p in zip(units,source)])
            direction = (_CT_STEP[past]==source[:,None]).argmax(1)
            forecast = _CT_STEP[source,direction]
            for mask in ([v[2]=='COLLECTOR' and v[1]<=35 for k,v in units],
                         [v[2]=='COLLECTOR' and v[1]>35 for k,v in units]):
                relevant = np.broadcast_to(np.array(mask)[None,:],(len(pos),len(source)))
                if team is own:
                    relevant = relevant & (source[None,:]!=pos[:,None])
                nd = np.where(relevant[:,None,:],_CT_DIST[next_cells][:,:,forecast],15).min(2)
                add(nd==0)
                add(nd==1)
                add(np.minimum(nd,6)/6)
        else:
            for _ in range(6):
                add(0)
    return keys,np.concatenate((base,np.stack(columns,axis=-1).astype(np.float32)),axis=-1)


def _af_predictions(obs, previous):
    step,side=obs['step'],1-obs['player']
    players=obs['players']
    cache=_ST.get('ambush_moves')
    if cache is not None and cache['step']==step and step!=0:
        return cache['current']
    keys,X=_af_rows(players,side,step,previous)
    trust=np.zeros((2,3))
    if cache is not None and step>0 and cache['step']==step-1:
        trust=cache['trust']*.90
        samples=[[],[]]
        for k,(p,group,choices) in cache['pending'].items():
            unit=players[side][2].get(k)
            if unit is None:
                continue
            which=np.flatnonzero(_CT_STEP[p]==unit[0])
            if len(which)==1:
                samples[group].append(np.log(np.maximum(.015,choices[:,which[0]])))
        for group,items in enumerate(samples):
            if items:
                z=np.mean(items,axis=0)
                trust[group]+=z-z.mean()
    pending,current={},{}
    if keys:
        field=(np.maximum(X@_AF_W1+_AF_B1,0)@_AF_W2+_AF_B2).squeeze(-1)
        elite=(np.maximum(X[:,:,:_CT_W1.shape[0]]@_CT_W1+_CT_B1,0)@_CT_W2+_CT_B2).squeeze(-1)
        pos=[players[side][2][k][0] for k in keys]
        primary=_ST.get('v5_history',{}).get('opponent')
        native=primary[0][pos] if primary is not None else field
        logits=np.stack((field,elite,native),axis=1)
        probs=np.exp(logits-logits.max(2,keepdims=True))
        probs=.965*probs/probs.sum(2,keepdims=True)+.007
        for i,k in enumerate(keys):
            group=int(players[side][2][k][1]>=60)
            merit=.68*trust[group]+np.log([.46,.24,.30])
            blend=np.exp(merit-merit.max())
            blend=.85*blend/blend.sum()+.05
            pending[k]=(pos[i],group,probs[i])
            current[k]=blend@probs[i]
    _ST['ambush_moves']={'step':step,'pending':pending,'trust':trust,'current':current}
    return current


def _af_play(obs,previous,act,root):
    # Observe even peaceful turns to learn this opponent's preferences.
    _af_predictions(obs,previous)
    return _ct_pursuit(obs,previous,act,root)

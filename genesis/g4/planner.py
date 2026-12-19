"""Search refinement after the frozen Orbit proposal. Uses no player identity or future input."""
_G4_TRACE={'turns':0,'probed':0,'refined':0,'changed':0,'nodes':0,'depth':0,'deadline':0}
_G4_PREV=None
_G4_SKILL=np.zeros(3)
_G4_WORK=np.empty((96,56,SIZE,SIZE),np.float32)


def _g4_weights(obs):
    # Score only last-turn disagreements with a now visible surviving worker.
    # A vanished worker's actual direction is ambiguous.
    global _G4_PREV
    if obs['step']==0:
        _G4_PREV=None
        _G4_SKILL.fill(0.)
        for k in _G4_TRACE:
            _G4_TRACE[k]=0
    workers=obs['players'][1-int(obs['player'])][2]
    if _G4_PREV is not None and _G4_PREV[0]+1==obs['step']:
        delta=np.zeros(3)
        for wid,choices in _G4_PREV[1]:
            if wid in workers:
                hit=(np.asarray(choices)==workers[wid][0]).astype(float)
                delta+=hit-hit.mean()
        _G4_SKILL[:]=np.clip(.94*_G4_SKILL+.18*delta,-1.1,1.1)
    _G4_PREV=None
    weights=np.array([.51,.32,.17])*np.exp(_G4_SKILL)
    return .85*weights/weights.sum()+.05


def _g4_replies(board,side,predictions,weights):
    global _G4_PREV
    distinct=[]
    mass=[]
    for a,w in zip(predictions,weights):
        if a not in distinct:
            distinct.append(a)
            mass.append(0.)
        mass[distinct.index(a)]+=w
    records=[]
    for wid,(p,_,_) in board.workers[side].items():
        cells=[move_pos(p,ACT_TO_IDX[a.get(wid)]) for a in predictions]
        if len(set(cells))>1:
            records.append((wid,cells))
    _G4_PREV=(board.step,records)
    return distinct,np.asarray(mass)


def _g4_batch(states,known,cfg):
    # A fixed-size workspace bounds the largest feature batch, even on crowded turns.
    count=2*len(states)
    assert count<=len(_G4_WORK)
    views=[]
    for b in states:
        players=b.to_players()
        for side in (0,1):
            view=dict(player=side,step=b.step,players=players,carbon=b.carbon,
                      trees={},remainingOverageTime=5.)
            _G4_WORK[len(views)]=encode_planes(view,b.carbon,known,None,cfg)
            views.append(view)
    return views,_G4_WORK[:count]


def _g4_combine(values,weight):
    # All rows include the very same replies as row zero (the incumbent).
    outcome=np.asarray(values).reshape(-1,len(weight))
    gain=outcome-outcome[:1]
    return .88*(gain@weight)+.12*gain.min(1)


def _g4_future(states,known,cfg,side,depth):
    views,x=_g4_batch(states,known,cfg)
    mv,rc,nnval=_G4.forward_batch(x)
    values=_g4_score(states,side,cfg,nnval,_G4_COEF)
    if depth<=2:
        # Combine a second, independently trained continuation policy on close decisions.
        lm,lr,_=_LIGHT_NET.forward_batch(x)
        mv=.29*mv+.71*lm
        rc=.29*rc+.71*lr
    else:
        # Keep the strong tactical policy in deeper continuations.
        lm,lr,_=_LIGHT_NET.forward_batch(x)
        mv=.17*mv+.83*lm
        rc=.17*rc+.83*lr
    actions=[decode_actions(view,mv[j],rc[j],cfg) for j,view in enumerate(views)]
    return values,actions


def _g4_refine(obs,opp,belief,known,logits,planes,cfg,start,anchor,weights):
    side=int(obs['player'])
    board=SimState.from_obs(obs,belief)
    left=cfg.get('episodeSteps',300)-1-board.step
    mv,rc,emv,erc=logits
    greedy=decode_actions(opp,emv,erc,cfg)
    tactical=_plans(board,1-side,emv,erc,anchor,cfg,12)
    if not tactical or not _valid(board,side,anchor):
        return anchor
    worlds=_replies(tactical,greedy,board,1-side)
    predicted=worlds[0]
    # The opposing search has the same observed board but no privileged enemy carbon.
    # Spend on it primarily when the two sides could interact.
    near=any(RING_DIST[p][q]<=3 for p,_,_ in board.workers[side].values()
             for q,_,_ in board.workers[1-side].values())
    if (near or left<=10) and _CLOCK()-start<.265:
        forecast=_choose(opp,obs,belief,known,(emv,erc,mv,rc),cfg,start)
        if _valid(board,1-side,forecast):
            predicted=forecast
            _G4_TRACE['probed']+=1
    if _CLOCK()-start>.505:
        _G4_TRACE['deadline']+=1
        return anchor
    gmv,grc,_=_G4.forward_batch(planes)
    blend_mv=.84*mv+.16*gmv[0]
    blend_rc=.84*rc+.16*grc[0]
    options=_plans(board,side,blend_mv,blend_rc,predicted,cfg,14)
    if not options:
        return anchor
    # Retain a third independently predicted response when no useful adversarial
    # deviation can be constructed from the opponent plan beam.
    backup=worlds[-1]
    if backup==predicted or len(worlds)==1:
        independent=decode_actions(opp,gmv[1],grc[1],cfg)
        if _valid(board,1-side,independent):
            backup=independent
    replies,weights=_g4_replies(board,1-side,[predicted,worlds[0],backup],weights)
    m=len(replies)
    plans=[anchor]
    lp=[0.]
    for a,score in options:
        if a not in plans:
            plans.append(a)
            lp.append(min(0.,score-options[0][1]))
        if len(plans)>=16:
            break
    if len(plans)==1:
        return anchor
    states=[_step(board,side,a,b,cfg) for a in plans for b in replies]
    _G4_TRACE['nodes']+=len(states)
    first=_g4_combine(_state_values(states,side,cfg,start),weights)
    order=[0]+sorted(range(1,len(plans)),key=lambda i:-first[i]-10*lp[i])
    keep=order[:min(len(order),max(5,14//m))]
    states=[states[j*m+k] for j in keep for k in range(m)]
    score=first[keep]
    depth=1
    voted=[]
    best_time=.0
    # Compare complete batches only. With very few turns left, maximize banked cash.
    while depth<min(left,9):
        used=_CLOCK()-start
        if used+max(.045,best_time*1.45)>.675:
            _G4_TRACE['deadline']+=1
            break
        tick=_CLOCK()
        values,actions=_g4_future(states,known,cfg,side,depth)
        score=_g4_combine(values,weights)
        if depth>=3:
            voted.append(dict(zip(keep,score)))
        cap=5 if depth==1 else 4 if depth<4 else 3
        indices=[0]+sorted(range(1,len(keep)),key=lambda j:-score[j]-10*lp[keep[j]])[:cap-1]
        slots=[j*m+k for j in indices for k in range(m)]
        states=[step_state(states[h],actions[2*h],actions[2*h+1],cfg) for h in slots]
        _G4_TRACE['nodes']+=len(states)
        keep=[keep[j] for j in indices]
        depth+=1
        best_time=max(best_time,_CLOCK()-tick)
    _G4_TRACE['depth']+=depth
    if depth<min(left,3):
        return anchor
    _G4_TRACE['refined']+=1
    if depth==left:
        score=_g4_combine([b.cash[side]-b.cash[1-side] for b in states],weights)
        threshold=0.
    else:
        final=_g4_combine(_state_values(states,side,cfg,start),weights)
        score=[]
        for j,i in enumerate(keep):
            mid=sum(v[i] for v in voted)/len(voted) if voted else final[j]
            score.append(.54*mid+.34*final[j]+.12*first[i]+11*lp[i])
        threshold=13. if near else 19.
    j=int(np.argmax(score))
    if score[j]>threshold and j:
        _G4_TRACE['changed']+=1
        return plans[keep[j]]
    return anchor


def agent(observation,configuration=None):
    global _TRACKER,_HIST
    start=_CLOCK()
    cfg=configuration or DEFAULT_CFG
    side=int(observation['player'])
    if _TRACKER is None or observation['step']==0 or _TRACKER.me!=side:
        bases=[int(q) for p in observation['players'] for q in p[1].values()]
        _TRACKER=BeliefTracker(side,bases)
        _HIST=HistoryTracker()
        for key in _S_STATS:
            _S_STATS[key]=0
    weights=_g4_weights(observation)
    _G4_TRACE['turns']+=1
    belief,known=_TRACKER.update(observation)
    x,y,opp=encode_root_pair(observation,belief,known,_HIST,cfg)
    logits=_root_logits(observation,opp,x,y)
    anchor=_choose(observation,opp,belief,known,logits,cfg,start)
    if _CLOCK()-start>.42 or observation.get('remainingOverageTime',5.)<1.:
        _G4_TRACE['deadline']+=1
        return anchor
    return _g4_refine(observation,opp,belief,known,logits,np.stack([x,y]),cfg,start,anchor,weights)

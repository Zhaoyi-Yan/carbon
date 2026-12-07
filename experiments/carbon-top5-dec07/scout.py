"""Learn and allocate one forward hunter before an opposing carrier is in contact."""
def _scout_rows(players,side,step,previous):
    keys,X=_af_rows(players,side,step,previous)
    if not keys:return keys,X
    own,opp=players[side],players[1-side]
    origins=[own[2][k][0] for k in keys]
    land=_CT_STEP[origins]
    bases=list(opp[1].values())
    to_bank=_CT_DIST[:,bases].min(1)
    to_our=_CT_DIST[:,list(own[1].values())].min(1)
    prize=[v for v in opp[2].values() if v[2]=='COLLECTOR' and v[1]>=25]
    shape=land.shape
    traffic=np.zeros(225)
    for pos,cargo,_ in prize:
        # Concentrate pressure on intermediate cells of short, live return routes.
        route=_CT_DIST[pos]+to_bank-to_bank[pos]
        heat=np.exp(-.83*route-.30*_CT_DIST[pos]) * np.clip(cargo/160,.16,2.5)
        traffic+=np.where((to_bank>0)&(to_bank<=to_bank[pos]+1),heat,0)
    close=[v[0] for v in opp[2].values() if v[2]=='COLLECTOR' and v[1]<25]
    shield=_CT_DIST[:,close].min(1) if close else np.full(225,15)
    cols=[traffic[land],traffic[_CT_STEP[land]].max(2),to_bank[land]/10,
          (to_our[land]-to_bank[land])/10, np.minimum(shield[land],5)/5]
    if prize:
        target=np.array([w[0] for w in prize])
        d=_CT_DIST[land][:,:,target]
        weights=np.minimum(np.array([w[1] for w in prize])/200,2)
        cols.append((weights/(1+.4*d)**1.6).max(2))
    else:cols.append(np.zeros(shape))
    return keys,np.concatenate((X,np.stack(cols,axis=-1).astype(np.float32)),axis=-1)


def _scout_play(obs,previous,act,root):
    base=dict(act)
    act=_af_play(obs,previous,act,root)
    side,step=obs['player'],obs['step']
    players=obs['players']
    own,opp=players[side],players[1-side]
    if not 18<=step<=278 or len(own[2])<6 or (len(own[2])<9 and own[0]<36):
        return act
    if not any(w[2]=='COLLECTOR' and w[1]>=25 for w in opp[2].values()):
        return act
    keys,X=_scout_rows(players,side,step,previous)
    if not keys:return act
    hidden=np.maximum(X@_SC_W1+_SC_B1,0)
    heads=hidden@_SC_W2+_SC_B2
    planned={k:int(_CT_STEP[v[0],_CT_ACTIONS.index(act.get(k,'NONE'))]) for k,v in own[2].items()}
    counts=np.bincount(list(planned.values())+[p for k,p in own[1].items() if k in act],minlength=225)
    prey=[v[0] for v in opp[2].values() if v[2]=='COLLECTOR' and v[1]>=25]
    defense=[v[0] for v in opp[2].values() if v[2]=='COLLECTOR' and v[1]<35]
    homes=list(opp[1].values())
    continuing=_ST.get('forward_hunter')
    selected=None
    for i,k in enumerate(keys):
        pos,load,_=own[2][k]
        if load>26 or counts[planned[k]]!=1 or base.get(k)!=act.get(k):continue
        proximity=_CT_DIST[pos,prey].min()
        if proximity<=1 or proximity>7:continue
        old=_CT_ACTIONS.index(act.get(k,'NONE'))
        labels=_CT_STEP[pos]
        policy=heads[i,:,0]
        success=1/(1+np.exp(-np.clip(heads[i,:,1],-20,20)))
        score=policy+np.log(np.maximum(success,.01))*.65
        score[(counts[labels]>0)&(labels!=planned[k])]=-1e5
        score[np.isin(labels,homes)]=-1e5
        if defense:
            risk=_CT_DIST[labels][:,defense].min(1)
            score[(risk<=1)&(risk<risk[old])]-=2.7
        score-=.18*np.clip(root[pos,old]-root[pos],0,5)
        best=int(score.argmax())
        if best==old or success[best]<.095 or score[best]-score[old]<.85:continue
        merit=success[best]+.07*min(3,score[best]-score[old])
        if continuing and continuing[0]==k and step-continuing[1]<=5:merit+=.14
        if selected is None or merit>selected[0]:selected=(merit,k,best)
    if selected:
        _,k,direction=selected
        _ST['forward_hunter']=(k,step)
        if direction:act[k]=_CT_ACTIONS[direction]
        else:act.pop(k,None)
    return act

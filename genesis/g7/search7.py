"""Only the real root commits memory. Simulated observations are branch-local."""
_G7MEM=_G7Memory()
_G7LIKES={}
_G4_TRACE.update(gru=0,branches=0,counters=0,reweighted=0)


def _g7_predict(mem,players,s,t,carbon,known,mv,alpha):
    workers=players[s][2]
    pos=[q for q,_,_ in workers.values()]
    logs=mv[:,pos].T
    f,x,links=mem.features(players,s,t,carbon,known,logs)
    delta,h=_g7infer(_G7PARAM,f,x,links,mem.h)
    mem.h[:11]=h
    z=.72*logs+delta
    # Preserve the planning scale and back off if the rollout prior differs from training.
    correction=z-logs
    correction-=correction.mean(1,keepdims=True)
    mv[:,pos]+=alpha*np.clip(correction,-3.,3.).T
    return dict(zip(workers,_g7prob(z)))


def _g7_root(obs,belief,known,logits):
    global _G7LIKES
    _G7LIKES=_g7_predict(_G7MEM,obs['players'],1-int(obs['player']),obs['step'],
                          belief,known,logits[2],.86)
    _G4_TRACE['gru']+=1


def _g7_mass(predictions,weights):
    # Use only workers whose proposed movement differs. Avoid multiplying ten marginals.
    evidence=[]
    for w,p in _G7LIKES.items():
        a=[ACT_TO_IDX[j.get(w)] for j in predictions]
        if len(set(a))>1:
            evidence.append(np.log(.02+p[a]))
    if not evidence:
        return weights
    ll=np.mean(evidence,0)
    shifted=weights*np.exp(np.clip(.55*(ll-ll.mean()),-.85,.85))
    _G4_TRACE['reweighted']+=1
    return .2*weights+.8*shifted/shifted.sum()


def _g7_fork(parent,view,known,mv):
    # A child's records replace, and never mutate, its parent's previous records.
    child=_G7Memory()
    child.key,child.prev=parent.key,parent.prev
    child.h[:]=parent.h
    prob=_g7_predict(child,view['players'],view['player'],view['step'],view['carbon'],known,mv,.33)
    _G4_TRACE['branches']+=1
    return child,prob


def _g7_counter(state,us,ours,theirs,prob):
    # Stress one reply branch with a plausible best response to the projected joint order.
    # All decisions here are counterfactual. No unseen real opponent move is used.
    foe=1-us
    targets={q:(b,k) for q,b,k in _destinations(state,us,ours)}
    occupied={q for q,b,k in _destinations(state,foe,theirs)}
    occupied.update(q for w,q in state.bases[foe].items() if w in theirs)
    forbidden=set(state.bases[us].values())
    best,choice=0.,None
    for w,(p,b,k) in state.workers[foe].items():
        a=ACT_TO_IDX[theirs.get(w)]
        cur=move_pos(p,a)
        def swing(q):
            if q not in targets:
                return 0.
            d,kind=targets[q]
            if k=='COLLECTOR' and (kind=='PLANTER' or d>b):
                return 48.+min(200.,d)
            if kind=='COLLECTOR' and (k=='PLANTER' or b>d):
                return -48.-min(200.,b)
            return 0.
        base=swing(cur)
        pr=prob[w]
        for j,q in enumerate((p,)+NB4[p]):
            if q in occupied or q in forbidden or pr[j]<.025:
                continue
            value=swing(q)-base
            if value<=0:
                continue
            score=value-23.*max(0.,math.log((pr[a]+.01)/(pr[j]+.01)))
            if score>best:
                best,choice=score,(w,j)
    if choice:
        w,j=choice
        other=theirs.copy()
        if j:
            other[w]=ACTIONS[j]
        else:
            other.pop(w,None)
        if _valid(state,foe,other):
            _G4_TRACE['counters']+=1
            return other
    return theirs

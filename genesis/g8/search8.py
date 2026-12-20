"""A. Penalise uncovered expected loss. B. Add a shared legal intercept to the search."""
_G4_TRACE.update(threat_turns=0,risk_cells=0,stress=0,cutoff=0,tail=0,escape=0)
_G8_CASES={}


def _g8_start(obs,original):
    global _G8_CASES
    _G8_CASES={}
    if not (_G8_RISK or _G8_ROUTES):
        return
    s=int(obs['player'])
    enemy=obs['players'][1-s][2]
    raw={w:_g7prob(original[:,p]) for w,(p,b,k) in enemy.items()}
    cases=list(_g8_cases(obs['players'],s,obs['step'],raw,_G7LIKES,_G7STEP,_G7D))
    if not cases:
        return
    _G4_TRACE['threat_turns']+=1
    if _G8_RISK:
        prob=_g8_prob(np.asarray([r[-1] for r in cases],np.float32),_G8PARAM)
        _G4_TRACE['risk_cells']+=len(cases)
    for i,(w,a,q,b,paths,f) in enumerate(cases):
        if q in obs['players'][s][1].values():
            continue  # The base can still bank collision cargo.
        p=float(prob[i]) if _G8_RISK else f[3]
        _G8_CASES[w,a]=(q,b,paths,p)


def _g8_hit(paths,cmd):
    return any(ACT_TO_IDX[cmd.get(u)]==j for u,j,*_ in paths)


def _g8_rerank(board,s,mv):
    if _G8_RISK:
        for (w,a),(q,b,paths,p) in _G8_CASES.items():
            # Partly relax the flat reachability penalty for unlikely blocks.
            cell=board.workers[s][w][0]
            mv[a,cell]+=min(4.,b/55)*(1.-3.*min(.7,p))


def _g8_reply(board,s,plans,weights,replies,mv,lp):
    if not _G8_ROUTES:
        return
    priority=[]
    for (w,a),(q,b,paths,p) in _G8_CASES.items():
        if any(_g8_hit(paths,r) for r in replies):
            continue
        first=next((i for i,act in enumerate(plans[:12]) if ACT_TO_IDX[act.get(w)]==a),None)
        if first is None:
            continue
        # Reserve search for severe outliers, even when probability is below 2.5%.
        if b<135 and (p<.02 or first>2):
            continue
        rank=(b+25)*(.07+min(.14,p))/(1+.27*first)
        priority.append((rank,w,a,b,p,paths,first))
    for _,w,a,b,p,paths,first in sorted(priority,key=lambda x:-x[0]):
        for u,j,*_ in sorted(paths,key=lambda x:-(x[2]+x[3])):
            for r in replies:
                stress=r.copy()
                if j:
                    stress[u]=ACTIONS[j]
                else:
                    stress.pop(u,None)
                if not _valid(board,1-s,stress):
                    continue
                _G4_TRACE['stress']+=1
                _G4_TRACE['tail']+=int(p<.10)
                # Every candidate gets the same response, including the incumbent.
                if len(replies)==2 and replies[0]==replies[1]:
                    replies.pop()
                    weights=np.array([1.])
                mass=min(.19,max(.02,p))
                replies.append(stress)
                weights=np.append(weights*(1-mass),mass)
                # Ensure a legal alternative is considered when the entire beam
                # shares the threatened anchor destination.
                if first==0 and all(ACT_TO_IDX[z.get(w)]==a for z in plans):
                    src=board.workers[s][w][0]
                    for alt in sorted(range(5),key=lambda i:-mv[i,src]):
                        q=move_pos(src,alt)
                        if (w,alt) in _G8_CASES or q in board.bases[1-s].values():
                            continue
                        altplan=plans[0].copy()
                        if alt:
                            altplan[w]=ACTIONS[alt]
                        else:
                            altplan.pop(w,None)
                        if _valid(board,s,altplan):
                            plans.insert(1,altplan)
                            lp.insert(1,-min(3.,max(.5,mv[a,src]-mv[alt,src])))
                            _G4_TRACE['escape']+=1
                            break
                return weights


def _g8_adjust(plans,weights,replies):
    penalty=np.zeros(len(plans))
    if _G8_RISK:
        for (w,a),(q,b,paths,p) in _G8_CASES.items():
            covered=sum(z for z,r in zip(weights,replies) if _g8_hit(paths,r))
            # Do not charge again for probability already represented in rollouts.
            fee=min(160.,.78*(b+30)*max(0.,p-covered))
            for i,r in enumerate(plans):
                if ACT_TO_IDX[r.get(w)]==a:
                    penalty[i]+=fee
    return penalty[0]-penalty


def _g8_cutoff(board,s,plans,replies,weights):
    # A collector outside immediate reach can approach a homeward bottleneck now,
    # then counter the simulated move at depth 1. Avoid assigning the enemy a
    # free hit when the carrier never follows that path.
    if not _G8_ROUTES or board.step>=297 or len(plans)<2:
        return
    homes=set(board.bases[s].values())
    best=0.
    attack=None
    for w,(p,b,k) in board.workers[s].items():
        if b<170 or k!='COLLECTOR':
            continue
        actions=[ACT_TO_IDX[plan.get(w)] for plan in plans[:12]]
        if len(set(actions))==1:
            continue
        for a in set(actions[:4]):
            q=move_pos(p,a)
            d=min(RING_DIST[q][v] for v in homes)
            if d<2:
                continue
            gates=[z for z in NB4[q] if min(RING_DIST[z][v] for v in homes)<d]
            for z in gates:
                for u,(r,c,h) in board.workers[1-s].items():
                    if h!='COLLECTOR' or c>=b or RING_DIST[r][z]!=2:
                        continue
                    if any(RING_DIST[move_pos(r,ACT_TO_IDX[g.get(u)])][z]<=1 for g in replies):
                        continue
                    for j,y in enumerate(NB4[r],1):
                        if RING_DIST[y][z]!=1 or y in homes or y==q:
                            continue
                        prob=float(_G7LIKES[u][j])
                        value=(b-c)*(.045+min(.12,prob))/(len(gates)*(1+.25*actions.index(a)))
                        if value<=best:
                            continue
                        for order in replies:
                            other=order.copy()
                            other[u]=ACTIONS[j]
                            if _valid(board,1-s,other):
                                best,attack=value,(other,prob)
                                break
    if attack is None:
        return
    stress,p=attack
    if len(replies)==2 and replies[0]==replies[1]:
        replies.pop()
        weights=np.array([1.])
    _G4_TRACE['cutoff']+=1
    _G4_TRACE['tail']+=int(p<.10)
    replies.append(stress)
    mass=min(.12,max(.02,p))
    return np.append(weights*(1-mass),mass)

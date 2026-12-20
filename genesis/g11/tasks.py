"""G11. Short commitments, joint allocations and matched adversarial replies."""
_G4_TRACE.update(task_roots=0,packages=0,alternatives=0,protected=0,
                 carried=0,cancelled=0,pressure=0,redirects=0,switched=0,merged=0)
_G11_MEM=None
_G11_NEAR=[tuple(i for i,d in enumerate(row) if d<=2) for row in RING_DIST]
_G11_MODES=(
    (0.,1.30,.58,.47,.86,.42),  # route, mine, plant, cover, intercept
    (0.,.52,1.02,1.24,.39,.40),
    (0.,.61,.45,.43,1.00,1.33),
    (0.,.86,.84,.87,.82,.83))
_G11_FREE=(0,-1,None)


def _dest11(b,s,w,a):
    return move_pos(b.workers[s][w][0],ACT_TO_IDX[a.get(w)])


def _home11(p,bases):
    return min(RING_DIST[p][q] for q in bases)


def _safe11(b,s,p,c,k):
    if p in b.bases[s].values():
        return True
    return not any(t=='COLLECTOR' and (k=='PLANTER' or a<=c) and RING_DIST[p][q]<=1
                   for q,a,t in b.workers[1-s].values())


def _recall11(b,s):
    global _G11_MEM
    last=_G11_MEM
    _G11_MEM=None
    if not last or last[:2]!=(s,b.step) or b.step==0:
        return {}
    out={}
    for w,(expect,task,expiry) in last[2].items():
        unit=b.workers[s].get(w)
        if unit and unit[0]==expect and expiry>=b.step and _live11(b,s,unit,task):
            out[w]=(task,expiry)
    _G4_TRACE['carried']+=len(out)
    _G4_TRACE['cancelled']+=len(last[2])-len(out)
    return out


def _live11(b,s,unit,task):
    role,q,who=task
    p,c,k=unit
    if role==1:
        return c>=45 and q in b.bases[s].values() and RING_DIST[p][q]<=299-b.step
    if role==2:
        return b.carbon[q]>=15 and c<130 and RING_DIST[p][q]<=2
    if role==3:
        return (not any(u==q for u,a in b.trees[s].values()) and RING_DIST[p][q]<=2
                and not any(t=='COLLECTOR' and RING_DIST[q][x]<=1 for x,a,t in b.workers[1-s].values()))
    if role in (4,5):
        victim=b.workers[1-s if role==5 else s].get(who)
        return c<=22 and victim and victim[1]>=70 and RING_DIST[p][q]<=3 and RING_DIST[victim[0]][q]<=4
    return False


def _remember11(b,s,order,tasks,memo):
    global _G11_MEM
    follow={}
    for w,task in tasks.items():
        role,goal,target=task
        p=_dest11(b,s,w,order)
        if not role or (p==goal and (role==1 or w not in order)):
            continue
        if w in memo and task==memo[w][0]:
            until=memo[w][1]
        else:
            until=b.step+(3 if role==1 else 2)
        if until>b.step:
            follow[w]=(p,task,until)
    _G11_MEM=(s,b.step+1,follow)
    return order


def _lanes11(b,s):
    # Time-indexed gates on shortest home paths, for screens and interception.
    gates=[]
    homes=tuple(b.bases[s].values())
    for w,(p,c,k) in b.workers[s].items():
        if k!='COLLECTOR' or c<90:
            continue
        d=_home11(p,homes)
        if d<2:
            continue
        for q in _G11_NEAR[p]:
            t=RING_DIST[p][q]
            if 0<t<d and _home11(q,homes)==d-t:
                gates.append((w,q,t,c))
    return gates


def _offers11(b,s,mv,cfg,old):
    # One worker may bid on a location, a specific interception, or a depot
    # arrival time. This differs from grouping by next cell only.
    home=tuple(b.bases[s].values())
    forbidden=set(b.bases[1-s].values())
    forest={q for side in b.trees for q,age in side.values()}
    enemy={q:50-age for q,age in b.trees[1-s].values()}
    lanes=_lanes11(b,1-s)
    foe=[(p,c) for p,c,k in b.workers[1-s].values() if k=='COLLECTOR']
    defend=[z for z in _lanes11(b,s) if any(a<=z[3] and RING_DIST[p][z[1]]<=z[2]+1 for p,a in foe)]
    risk=[_INF]*225
    for p,c in foe:
        for q in (p,)+NB4[p]:
            risk[q]=min(risk[q],c)
    price=plant_price(b.to_players(),s,cfg)
    left=299-b.step
    menu={}
    for w,(p,c,k) in b.workers[s].items():
        col=k=='COLLECTOR'
        d=_home11(p,home)
        jobs=[]
        if col and c>=45 and d<=left:
            for q in home:
                r=RING_DIST[p][q]
                if r and r<=d+1 and r<=left:
                    jobs.append((1,q,None,min(3.,c/85.)+.55*(left<=d+4)-.45*(r-d)))
        if col and c<130 and left>d+2:
            for q in _G11_NEAR[p]:
                if q not in forest and q not in forbidden and b.carbon[q]>=15 and risk[q]>c:
                    dist=RING_DIST[p][q]
                    if dist+1+_home11(q,home)<=left:
                        jobs.append((2,q,None,min(2.7,b.carbon[q]/33.)/(1.+.39*dist)))
        if col and c<18:
            for role,gates in ((4,defend),(5,lanes)):
                for target,q,t,cargo in gates:
                    if role==4 and t==1: # cover a flank, never occupy the carrier's own cell
                        for z in NB4[q]:
                            if z not in forbidden and RING_DIST[p][z]<=1 and risk[z]<_INF:
                                jobs.append((4,z,target,min(2.4,cargo/100.)))
                    if role==5 and RING_DIST[p][q]<=t:
                        jobs.append((5,q,target,min(3.,cargo/77.)/(.7+.32*t)))
        if not col and left>3:
            for q in _G11_NEAR[p]:
                if q in home or q in forbidden or (q in forest and q not in enemy) or risk[q]<_INF:
                    continue
                t=RING_DIST[p][q]
                life=min(left-t-1,enemy.get(q,50))
                if life<2:
                    continue
                spring=0.
                for r in NB4[q]:
                    if r not in forest and b.carbon[r]>0:
                        n=1+sum(z in forest and z!=q for z in NB4[r])
                        spring+=b.carbon[r]*(1.-(1.-.0375*n)**life)/n
                value=(2*spring-20 if q in enemy else spring-price)
                if value>6:
                    jobs.append((3,q,None,min(2.75,value/43.)/(1.+.37*t)))
        choices=[]
        peak=float(max(mv[:,p]))
        for a,q in enumerate((p,)+NB4[p]):
            if q in forbidden:
                continue
            diff=float(mv[a,p])-peak
            if col and c>=12 and d<=left and _home11(q,home)>=left:
                continue
            safe=(q in home or (risk[q]>c if col else risk[q]==_INF))
            if not safe:
                diff-=18. if (not col or c>0) else 1.
            bids=[]
            if safe:
                for role,goal,who,util in jobs:
                    if (p==goal and not a) or RING_DIST[q][goal]<RING_DIST[p][goal]:
                        key=(role,goal,who)
                        continuity=w in old and old[w][0]==key
                        bids.append((key,util,.67 if continuity else 0.))
            choices.append((a,q,diff,bids))
        menu[w]=choices
    return menu


def _assign11(b,s,menu,reference,mode):
    # Bid for tasks first, then solve a bounded joint movement assignment.
    # Keep the original hires fixed so a worker cannot steal a spawn tile.
    weights=_G11_MODES[mode]
    reserved={q for w,q in b.bases[s].items() if w in reference}
    start={w:a for w,a in reference.items() if w in b.bases[s]}
    beam=[(0.,0.,set(reserved),set(),start,{})]
    for w in sorted(menu,key=lambda t:-b.workers[s][t][1]):
        p=b.workers[s][w][0]
        choices=[]
        for a,q,lp,bids in menu[w]:
            proposals=[]
            for task,u,carry in bids:
                role,goal,who=task
                token=(1,goal,RING_DIST[p][goal]) if role==1 else ((role,who) if role>=4 else (0,goal))
                proposals.append((weights[role]*u+carry,task,token))
            proposals.sort(key=lambda z:-z[0])
            pri=.49*(reference.get(w)==ACTIONS[a])
            choices.append((a,q,lp,pri,proposals))
        nxt=[]
        for score,prior,used,taken,order,alloc in beam:
            for a,q,lp,pri,bids in choices:
                if q in used:
                    continue
                utility,task,token=next((z for z in bids if z[2] not in taken),(0.,_G11_FREE,None))
                cmd=order.copy()
                if a:cmd[w]=ACTIONS[a]
                state=alloc.copy()
                if token:state[w]=task
                nxt.append((score+lp+pri+utility,prior+lp,used|{q},taken|{token} if token else taken,cmd,state))
        nxt.sort(key=lambda z:-z[0])
        beam=nxt[:9]
        if not beam:
            return []
    return beam


def _match11(menu,cmd):
    out={}
    for w,choices in menu.items():
        for a,q,lp,bids in choices:
            if ACTIONS[a]==cmd.get(w) and bids:
                out[w]=max(bids,key=lambda z:z[1]+z[2])[0]
    return out


def _portfolio11(b,s,menu,anchor,options,memo):
    # Preserve the incumbent and strongest unmodified plans. Reserve a
    # handful of slots for joint assignments without enlarging the network batch.
    orders=[anchor];priors=[0.]
    jobs=[_match11(menu,anchor)]
    special=set()
    def add(cmd,lp,role,is_new):
        if cmd in orders or len(orders)>=16 or not _valid(b,s,cmd):
            return
        if is_new:
            special.add(len(orders))
        orders.append(cmd)
        priors.append(lp)
        jobs.append(role)
    for cmd,l in options[:7]:
        add(cmd,min(0.,l-options[0][1]),_match11(menu,cmd),False)
    for mode in ([3,0,1,2] if memo else [0,1,2]):
        proposals=_assign11(b,s,menu,anchor,mode)
        for score,lp,_,_,cmd,roles in proposals:
            if cmd in orders:
                continue
            # Limit the incentive to spend a slot on an unrelated variation.
            changes=[w for w in roles if cmd.get(w)!=anchor.get(w)]
            if not changes:
                continue
            cost=.65+.35*len(changes)+.16*(proposals[0][0]-score)
            add(cmd,-min(3.5,cost),roles,True)
            break
    for cmd,l in options[7:]:
        add(cmd,min(0.,l-options[0][1]),_match11(menu,cmd),False)
    _G4_TRACE['task_roots']+=int(bool(special))
    _G4_TRACE['packages']+=len(special)
    return orders,priors,jobs,special


def _response11(b,s,mv,cfg,predicted,backup):
    # A common response hypothesis, independent of which friendly package
    # is being tested. Never feed the actual opponent command to the policy.
    if not any(k=='COLLECTOR' and c>=100 for p,c,k in b.workers[1-s].values()):
        return backup,{}
    if not any(k=='COLLECTOR' and c<18 for p,c,k in b.workers[s].values()):
        return backup,{}
    menu=_offers11(b,s,mv,cfg,{})
    for score,lp,_,_,cmd,jobs in _assign11(b,s,menu,predicted,2):
        traps={w:m for w,m in jobs.items() if m[0]==5}
        if traps and _valid(b,s,cmd):
            _G4_TRACE['pressure']+=1
            return cmd,traps
    return backup,{}


def _bias11(b,s,mv,missions,depth):
    # Soft intentions. Decode all workers jointly again after rescoring.
    for w,task in missions.items():
        unit=b.workers[s].get(w)
        if not unit or not _live11(b,s,unit,task):
            continue
        role,goal,who=task
        p,c,k=unit
        if role>=4:
            # Infer the next gate from the carrier's new position and nearby
            # depot. No lookahead into any simultaneously selected action.
            team=1-s if role==5 else s
            r=b.workers[team][who][0]
            if role==5 and RING_DIST[r][goal]>1:
                dst=b.bases[team].values()
                d=_home11(r,dst)
                goals=[x for x in NB4[r] if _home11(x,dst)<d and x not in dst]
                if goals:
                    goal=min(goals,key=lambda x:RING_DIST[p][x])
                    _G4_TRACE['redirects']+=1
        if p==goal and role==1:
            continue
        boost=(0.,.74,.44,.55,.65,1.42)[role]*(1.-.12*(depth-1))
        for a,q in enumerate((p,)+NB4[p]):
            if (p==goal and not a) or RING_DIST[q][goal]<RING_DIST[p][goal]:
                if _safe11(b,s,q,c,k):
                    mv[a,p]+=boost


def _fragile11(b,s):
    # A small penalty for routes with no escape, measured at simulated
    # positions on BOTH sides. No extra points just for moving cargo.
    foes=[(p,c) for p,c,k in b.workers[1-s].values() if k=='COLLECTOR']
    homes=tuple(b.bases[s].values())
    left=299-b.step
    risk=0.
    for p,c,k in b.workers[s].values():
        if k!='COLLECTOR' or c<90:
            continue
        dist=_home11(p,homes)
        if dist<2 or dist>left:
            continue
        nearby=[q for q,a in foes if a<=c and RING_DIST[p][q]<=2]
        if not nearby:continue
        movable=[q for q in NB4[p] if all(RING_DIST[q][u]>1 for u in nearby)]
        if not movable:
            risk+=c*.21
        elif not any(_home11(q,homes)<dist for q in movable):
            risk+=c*.055
    return min(80.,risk)


def _protect11(ranked,cap,ids,special,utility):
    take=ranked[:cap]
    if special and len(take)>2 and not any(ids[j] in special for j in take):
        alt=next((j for j in ranked[cap:] if ids[j] in special),None)
        if alt is not None and utility[alt]>=max(utility)-60.:
            take[-1]=alt
            _G4_TRACE['protected']+=1
    return take


def _finish11(obs,chosen):
    if obs['step']!=298:
        return chosen
    # Last action only. Multiple paid collectors can settle simultaneously
    # on their own base. Do not sacrifice workers while more turns remain.
    s=int(obs['player'])
    team=obs['players'][s]
    homes=set(team[1].values())
    used={p for w,p in team[1].items() if w in chosen}
    arrivals={}
    for w,(p,c,k) in team[2].items():
        q=move_pos(p,ACT_TO_IDX[chosen.get(w)])
        if q in homes:
            if c>0 and k=='COLLECTOR':
                arrivals[q]=arrivals.get(q,0)+1
            else:
                used.add(q)
    out=chosen.copy()
    for w,(p,c,k) in team[2].items():
        if c<=0 or k!='COLLECTOR' or move_pos(p,ACT_TO_IDX[chosen.get(w)]) in homes:
            continue
        for a,q in enumerate(NB4[p],1):
            if q in homes and q not in used:
                out[w]=ACTIONS[a]
                _G4_TRACE['merged']+=int(q in arrivals)
                arrivals[q]=arrivals.get(q,0)+1
                break
    return out

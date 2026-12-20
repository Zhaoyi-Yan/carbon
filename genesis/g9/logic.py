"""G9 additions to the frozen G6 policy. All geometry is toroidal."""
_G4_TRACE.update(proposals=0,returns=0,mining=0,exits=0,paths=0,ambushes=0,
                 pressure=0,escort=0,shared=0,settled=0)
_G9_SIDE=None
_G9_PATHS={}
_G9_HUNT=[None,None]


def _g9_dist(q,bases):
    return min(RING_DIST[q][z] for z in bases)


def _g9_put(cmd,uid,a):
    if a:
        cmd[uid]=ACTIONS[a]
    else:
        cmd.pop(uid,None)


def _g9_edit(board,s,plan,w,a,mv,hazard):
    # Change just one reservation, or move its blocker as a joint order.
    team=board.workers[s]
    q=move_pos(team[w][0],a)
    trial=plan.copy()
    _g9_put(trial,w,a)
    if _valid(board,s,trial):
        return trial
    if any(q==p and bid in plan for bid,p in board.bases[s].items()):
        return
    for u,(p,c,k) in team.items():
        if u==w or move_pos(p,ACT_TO_IDX[plan.get(u)])!=q:
            continue
        for j in sorted(range(5),key=lambda j:-mv[j,p]):
            r=move_pos(p,j)
            if r in board.bases[1-s].values() or r==q:
                continue
            if (k=='PLANTER' and hazard[r]<_INF) or (k=='COLLECTOR' and hazard[r]<c):
                continue
            _g9_put(trial,u,j)
            if _valid(board,s,trial):
                _G4_TRACE['escort']+=1
                return trial
        return


def _g9_portfolio(board,s,mv,hazard,options,width,left):
    if not options or s!=_G9_SIDE or width!=14 or left<=1:
        return options
    if not (_G9_C or _G9_T):
        return options
    incumbent,peak=options[0]
    homes=tuple(board.bases[s].values())
    forbidden=set(board.bases[1-s].values())
    extra=[]
    def offer(w,a,kind,penalty):
        if len(extra)>=5 or incumbent.get(w)==ACTIONS[a]:
            return
        cmd=_g9_edit(board,s,incumbent,w,a,mv,hazard)
        if cmd is None or any(cmd==p for p,_ in extra):
            return
        # Keep a small prior cost. The common board rollouts decide whether to use it.
        lp=max((lp for p,lp in options if p==cmd),default=-_INF)
        extra.append((cmd,max(lp,peak-penalty)))
        _G4_TRACE['proposals']+=1
        _G4_TRACE[kind]+=1
    loads=sorted(((w,p,b) for w,(p,b,k) in board.workers[s].items()
                  if k=='COLLECTOR' and b>=80),key=lambda x:-x[2])
    intents=[]
    if _G9_C:
        for w,p,b in loads[:3]:
            d=_g9_dist(p,homes)
            if d>left or d==0:
                continue
            acts=[]
            for a,q in enumerate((p,)+NB4[p]):
                if q in forbidden or (q not in homes and hazard[q]<=b):
                    continue
                dq=_g9_dist(q,homes)
                if dq>left-1:
                    continue
                exits=sum(hazard[r]>b and r not in forbidden for r in NB4[q])
                acts.append((a,dq,exits,float(mv[a,p])))
            closer=[r for r in acts if r[1]<d]
            if closer:
                a=max(closer,key=lambda x:x[3]+.48*x[2])[0]
                offer(w,a,'returns',.65 if b>=150 else 1.15)
            if left>d+1 and board.carbon[p]>=12 and any(x[0]==0 for x in acts):
                intents.append((w,0,'mining',1.65))
            if acts and any(hazard[q]<=b for q in (p,)+NB4[p]):
                a=max(acts,key=lambda x:(x[2],-x[1],x[3]))[0]
                intents.append((w,a,'exits',1.05))
    if _G9_T:
        for w,path in _G9_PATHS.items():
            if path:
                p,b,_=board.workers[s][w]
                q=path[0]
                if hazard[q]>b or q in homes:
                    offer(w,((p,)+NB4[p]).index(q),'paths',.7)
        hunt=_G9_HUNT[s]
        if hunt:
            offer(hunt[0],hunt[1],'ambushes',1.25)
    for params in intents:
        offer(*params)
    if not extra:
        return options
    return ([options[0]]+extra+[(p,k) for p,k in options[1:] if not any(p==a for a,_ in extra)])[:len(options)]


def _g9_path(board,s,w,left):
    # Six-ply beam. Reach on later turns is a soft cost, never a veto.
    pos,b,_=board.workers[s][w]
    homes=tuple(board.bases[s].values())
    avoid=set(board.bases[1-s].values())
    enemy=[q for q,c,k in board.workers[1-s].values() if k=='COLLECTOR' and c<=b]
    trees={q for q,age in board.trees[1-s].values() if age<49}
    cache={}
    beam=[(0.,pos,())]
    goals=[]
    horizon=min(6,left)
    for t in range(1,horizon+1):
        nxt={}
        for cost,p,path in beam:
            for q in NB4[p]:
                if q in avoid or q==pos or q in path:
                    continue
                if q not in cache:
                    cache[q]=(_g9_dist(q,homes),min((RING_DIST[q][z] for z in enemy),default=16),
                              sum(z in trees for z in (q,)+NB8[q]))
                d,eta,tax=cache[q]
                if d>left-t or (d and t==1 and eta<=1):
                    continue
                risk=0. if not d else (max(0.,t+1-eta)*1.8/(1+.6*t)+.7*tax)
                value=cost+1.+risk
                if not d:
                    goals.append((value,path+(q,)))
                elif q not in nxt or value<nxt[q][0]:
                    nxt[q]=(value,path+(q,))
        beam=sorted(((v,q,path) for q,(v,path) in nxt.items()),
                    key=lambda r:r[0]+1.18*cache[r[1]][0])[:6]
        if not beam:
            break
    goals.extend((c+1.22*cache[p][0],path) for c,p,path in beam)
    return min(goals,default=(0.,()))[1]


def _g9_hunter(board,s,paths):
    # Find an empty/low-load collector that can meet a returning carrier.
    best=0.
    result=None
    for target,path in paths.items():
        b=board.workers[1-s][target][1]
        for u,(p,c,k) in board.workers[s].items():
            if k!='COLLECTOR' or c>16 or c>=b:
                continue
            for t,q in enumerate(path[:5],1):
                if q in board.bases[1-s].values() or RING_DIST[p][q]>t:
                    continue
                score=(b-c)/(t+.65)
                if score<=best:
                    break
                choices=[(RING_DIST[r][q],a) for a,r in enumerate((p,)+NB4[p])
                         if r not in board.bases[1-s].values() and RING_DIST[r][q]<t]
                if choices:
                    best=score
                    result=(u,min(choices)[1],target,q,t)
                break
    return result


def _g9_prepare(board,s,left):
    global _G9_PATHS,_G9_HUNT
    _G9_PATHS={}
    _G9_HUNT=[None,None]
    if not _G9_T or left<3:
        return
    for h in (s,1-s):
        carriers=sorted(((-b,w) for w,(p,b,k) in board.workers[h].items()
                         if k=='COLLECTOR' and b>=115))[:3]
        paths={w:_g9_path(board,h,w,left) for _,w in carriers}
        if h==s:
            _G9_PATHS=paths
        _G9_HUNT[1-h]=_g9_hunter(board,1-h,paths)


def _g9_pressure(board,s,cmd):
    hunt=_G9_HUNT[s]
    if hunt:
        new=cmd.copy()
        _g9_put(new,hunt[0],hunt[1])
        if new!=cmd and _valid(board,s,new):
            _G4_TRACE['pressure']+=1
            return new
    return None


def _g9_continue(b,s,actions,j,depth,stress):
    # Only continue a planned route if the worker actually entered it.
    for w,path in _G9_PATHS.items():
        unit=b.workers[s].get(w)
        if not unit or len(path)<=depth or unit[0]!=path[depth-1] or unit[1]<80:
            continue
        q=path[depth]
        if q not in b.bases[s].values() and any(k=='COLLECTOR' and c<=unit[1] and RING_DIST[q][p]<=1
                                                 for p,c,k in b.workers[1-s].values()):
            continue
        trial=actions[j+s].copy()
        _g9_put(trial,w,NB4[unit[0]].index(q)+1)
        if _valid(b,s,trial):
            actions[j+s]=trial
    # Re-aim both hunters using projected orders in the simulated branch only.
    for h in (s,1-s):
        hunt=_G9_HUNT[h]
        if not hunt or (h!=s and not stress):
            continue
        u,_,target,gate,t=hunt
        hunter=b.workers[h].get(u)
        victim=b.workers[1-h].get(target)
        if not hunter or not victim or victim[1]<65 or hunter[1]>=victim[1]:
            continue
        p=hunter[0]
        q=move_pos(victim[0],ACT_TO_IDX[actions[j+1-h].get(target)])
        if RING_DIST[p][q]>1 and depth<t:
            q=gate
        if RING_DIST[p][q]>4:
            continue
        for a in sorted(range(5),key=lambda a:RING_DIST[move_pos(p,a)][q]):
            dest=move_pos(p,a)
            if dest in b.bases[1-h].values() or RING_DIST[dest][q]>=RING_DIST[p][q] and dest!=q:
                continue
            trial=actions[j+h].copy()
            _g9_put(trial,u,a)
            if _valid(b,h,trial):
                actions[j+h]=trial
                break


def _g9_valid(board,s,cmd):
    # A second carrier can sacrifice its worker only at a friendly depot.
    occupied={p:False for u,p in board.bases[s].items() if u in cmd}
    homes=board.bases[s].values()
    for q,b,k in _destinations(board,s,cmd):
        allowed=k=='COLLECTOR' and b>0 and q in homes
        if q in occupied and not (allowed and occupied[q]):
            return False
        occupied[q]=allowed
    return True


def _g9_finish(obs,belief,cmd,left):
    if not _G9_M or left>2:
        return cmd
    s=int(obs['player'])
    board=SimState.from_obs(obs,belief)
    if left==1:
        # Guarantee a payout when the base is one move away. Unrelated
        # workers, hires and occupied non-base squares keep the old rules.
        for w,(p,b,k) in board.workers[s].items():
            if k!='COLLECTOR' or not b:
                continue
            for q in board.bases[s].values():
                if q in NB4[p]:
                    test=cmd.copy()
                    _g9_put(test,w,1+NB4[p].index(q))
                    if _g9_valid(board,s,test):
                        cmd=test
    cells=[q for q,b,k in _destinations(board,s,cmd)
           if q in board.bases[s].values() and k=='COLLECTOR' and b>0]
    _G4_TRACE['settled']+=len(cells)-len(set(cells))
    return cmd


def _g9_bank(pos,cargo,dist,homes,reach,left):
    # Cash flows on the last action still count. Distinguish a free exit
    # from an adjacent threat that can cover every admissible escape.
    if dist>left:
        return 0.
    if dist<=1:
        return cargo*.995
    if cargo<55 and left>dist+2:
        return cargo*(.91**dist)
    progress=free=0
    for q in NB4[pos]:
        if reach.get(q,_INF)<=cargo:
            continue
        next_d=min(RING_DIST[q][h] for h in homes)
        if next_d<=left-1:
            free+=1
            progress+=int(next_d<dist)
    if not progress:
        survival=.66 if free else (.35 if reach.get(pos,_INF)>cargo and left>dist else .12)
    else:
        survival=1. if progress>1 else .91
    distance_discount=(.963 if left<=dist+3 else .935)**dist
    return cargo*survival*distance_discount


def _g9_reserve(carbon,owners,rate,reserve):
    # Adjacent trees share carbon until the first expires. Recompute the
    # absorption rate for the remaining trees at every subsequent expiry.
    start=0
    for end in sorted(set(t for s,t in owners)):
        active=[s for s,t in owners if t>=end]
        n=len(active)
        taken=carbon*(1-(1-min(.95,rate*n))**(end-start))
        for s in active:
            reserve[s]+=taken/n
        carbon-=taken
        start=end

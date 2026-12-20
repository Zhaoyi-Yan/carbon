_G4_TRACE.update(route_roots=0,route_plans=0,pursuit=0,double_gate=0,
                 route_chosen=0,carried=0,cancelled=0,direct=0,detour=0,clear=0)
_G12_NEXT=None


def _hunt12(b,s,w,predicted):
    # Red team knows the current board and the carrier but not the simultaneous
    # command. Find up to two cheap interceptors for different homeward gates.
    unit=b.workers[s].get(w)
    if not unit or unit[1]<55:return None
    p,c,_=unit
    homes=tuple(b.bases[s].values())
    d=_d12(p,homes)
    if d<=1:return None
    gates={}
    front={p}
    for i in range(1,min(4,d)):
        front={q for r in front for q in NB4[r] if _d12(q,homes)==d-i}
        for q in sorted(front):gates[q]=i
    bids=[]
    e=1-s
    for u,(r,h,k) in b.workers[e].items():
        if k!='COLLECTOR' or h>=min(c,60.) or RING_DIST[r][p]>6:continue
        avoid=_holes12(b,e,predicted,u)
        preferred=_dest12(b,e,u,predicted)
        for g,i in gates.items():
            if RING_DIST[r][g]>i:continue
            for z in (r,)+NB4[r]:
                if z in avoid or RING_DIST[z][g]>=i:continue
                if h and any(j=='COLLECTOR' and y<h and RING_DIST[z][x]<=1
                             for x,y,j in b.workers[s].values()):continue
                strength=(3.4/i+.48*(z==preferred)-.24*RING_DIST[z][g]
                          -.018*h-.22*(r==z and i>1))
                bids.append((strength,u,g,z))
    taken=set()
    used=set()
    cmd=predicted
    for _,u,g,z in sorted(bids,reverse=True):
        if u in used or g in taken or z in _holes12(b,e,cmd,u):continue
        cmd=_cmd12(b,e,cmd,u,z)
        used.add(u)
        taken.add(g)
        if len(used)==2:break
    if not used:return None
    return cmd,len(used)


def _resume12(b,s):
    global _G12_NEXT
    old=_G12_NEXT
    _G12_NEXT=None
    if old is None:return None
    side,t,w,mode,guard,path,expires=old
    u=b.workers[s].get(w)
    if (side!=s or t!=b.step or t>expires or not u or u[1]<60 or
            len(path)<2 or u[0]!=path[0] or (mode=='clear' and guard not in b.workers[s])):
        _G4_TRACE['cancelled']+=1
        return None
    _G4_TRACE['carried']+=1
    return w,mode,guard,path,expires


def _route_set12(b,s,anchor,old):
    targets=[]
    homes=tuple(b.bases[s].values())
    if old:
        targets.append((9999.,old[0]))
    for w,(p,c,k) in b.workers[s].items():
        if k!='COLLECTOR' or c<100 or (old and w==old[0]):continue
        d=_d12(p,homes)
        if not (6<=d<=299-b.step):continue
        near=min((RING_DIST[p][x] for x,h,j in b.workers[1-s].values()
                  if j=='COLLECTOR' and h<c),default=99)
        if near>5 and c<175:continue
        targets.append((c+12*d-18*min(near,6),w))
    for score,w in sorted(targets,reverse=True)[:2]:
        proposals=[]
        if old and old[0]==w:
            _,mode,guard,path,expires=old
            cmd,tail=_follow12(b,s,anchor,w,mode,guard,path)
            if tail:proposals.append((cmd,(w,mode,guard,tail,expires),-.12))
        modes,paths=_choices12(b,s,anchor,w)
        if 'direct' not in modes and paths:
            chosen=paths[0][1]
            modes['detour']=(_cmd12(b,s,anchor,w,chosen[0]),chosen,None)
        for mode,(cmd,path,guard) in modes.items():
            if any(cmd==a for a,_,_ in proposals):continue
            prior={'direct':-.56,'clear':-1.05,'detour':-.92}[mode]
            proposals.append((cmd,(w,mode,guard,path,b.step+2),prior))
        if proposals:
            # Plans may follow the natural move. Keep that unmodified reference
            # as a separate control, so future route guidance must also earn its place.
            return w,proposals
    return None,[]


def _pool12(b,s,anchor,options,proposals):
    plans=[anchor]
    lp=[0.]
    roles={}
    for cmd,mission,prior in proposals:
        if _valid(b,s,cmd):
            roles[len(plans)]=mission
            plans.append(cmd)
            lp.append(prior)
    for cmd,p in options:
        if cmd==anchor or cmd in plans[1+len(roles):]:continue
        plans.append(cmd)
        lp.append(min(0.,p-options[0][1]))
        if len(plans)==16:break
    if roles:
        _G4_TRACE['route_roots']+=1
        _G4_TRACE['route_plans']+=len(roles)
    return plans,lp,roles


def _push12(states,side,actions,missions,replies,hostile,w,depth):
    # One continuation per candidate/reply pair. A cut-off lane can have a
    # different reroute in each simulation, never shared between worlds.
    for row,b in enumerate(states):
        h=row%len(replies)
        if hostile is not None and h==len(replies)-1 and depth<=4:
            a=2*row+1-side
            counter=_hunt12(b,side,w,actions[a])
            if counter:actions[a]=counter[0]
        if missions[row] and depth<=2:
            uid,mode,guard,path,expires=missions[row]
            if b.step>expires:continue
            k=2*row+side
            actions[k],tail=_follow12(b,side,actions[k],uid,mode,guard,path)
            missions[row]=(uid,mode,guard,tail,expires) if tail else None


def _commit12(b,s,cmd,mission):
    global _G12_NEXT
    if mission:
        w,mode,guard,path,expires=mission
        _G4_TRACE['route_chosen']+=1
        _G4_TRACE[mode]+=1
        if expires>b.step and len(path)>1:
            _G12_NEXT=(s,b.step+1,w,mode,guard,path,expires)
    return cmd

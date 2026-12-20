# Plan to the depot, with separate costs for immediate threats, contested
# future junctions and travel through absorbing trees. No hidden map inputs.
def _d12(p,homes):
    return min(RING_DIST[p][h] for h in homes)


def _dest12(b,s,w,a):
    return move_pos(b.workers[s][w][0],ACT_TO_IDX[a.get(w)])


def _cmd12(b,s,a,w,dst):
    out=a.copy()
    p=b.workers[s][w][0]
    if p==dst:out.pop(w,None)
    else:out[w]=ACTIONS[NB4[p].index(dst)+1]
    return out


def _holes12(b,s,a,w):
    occ={q for k,q in b.bases[s].items() if k in a}
    occ.update(_dest12(b,s,u,a) for u in b.workers[s] if u!=w)
    occ.update(b.bases[1-s].values())
    return occ


def _routes12(b,s,a,w):
    # Try every legal first step. Dynamic programming shares suffixes between
    # paths; after the first step each suffix decreases distance to a depot.
    p,c,k=b.workers[s][w]
    homes=tuple(b.bases[s].values())
    away=set(b.bases[1-s].values())
    blocked=_holes12(b,s,a,w)
    d=_d12(p,homes)
    foes=[x for x,y,j in b.workers[1-s].values() if j=='COLLECTOR' and y<=c]
    toll={}
    for q,age in b.trees[1-s].values():
        for x in (q,)+NB8[q]:
            toll[x]=toll.get(x,0)+1
    prior=_dest12(b,s,w,a)
    cache={}
    def suffix(q,t):
        key=q,t
        if key in cache:return cache[key]
        if q in homes:
            return 0.,(q,)
        r=_d12(q,homes)
        risk=.26*toll.get(q,0)
        for x in foes:
            gap=RING_DIST[q][x]
            if t==1 and gap<=1:risk+=40.
            elif t<=5 and gap<=t:
                risk+=(1.65 if gap<=1 else .9)/(t-.25)
            elif t<=3 and gap==t+1:risk+=.14
        nxt=[suffix(u,t+1) for u in NB4[q] if u not in away and u!=p and _d12(u,homes)<r]
        cost,path=min(nxt,default=(999.,()))
        cache[key]=(cost+risk,(q,)+path)
        return cache[key]
    routes=[]
    for q in NB4[p]:
        nd=_d12(q,homes)
        if q in blocked or nd+1>299-b.step:continue
        cost,path=suffix(q,1)
        if cost>=30:continue
        routes.append((cost+.69*(1+nd-d)+.21*(q!=prior),path))
    routes.sort()
    return routes


def _screen12(b,s,a,w,path):
    # Only recruit a light worker that can contest an actual interceptor's
    # approach. Leave the carrier's reserved next cell clear.
    c=b.workers[s][w][1]
    foe=[(x,y) for x,y,k in b.workers[1-s].values() if k=='COLLECTOR' and y<=c]
    bids=[]
    for u,(p,h,k) in b.workers[s].items():
        if u==w or k!='COLLECTOR' or h>15:continue
        occ=_holes12(b,s,a,u)
        prior=_dest12(b,s,u,a)
        for i,q in enumerate(path[:3],1):
            for x,y in foe:
                if RING_DIST[x][q]>i or RING_DIST[p][x]>3 or h>y:continue
                for z in NB4[p]:
                    if z in occ or RING_DIST[z][x]>1 or RING_DIST[z][q]>2:continue
                    if any(r<h and RING_DIST[z][loc]<=1 for loc,r in foe):continue
                    score=(1.1*(z==x)+.55*(z==q)+.25*(z==prior)
                           -.25*RING_DIST[z][q]-.2*i+.18*(y>h))
                    bids.append((score,u,z))
    if not bids:return None
    _,u,z=max(bids)
    return _cmd12(b,s,a,u,z),u


def _choices12(b,s,a,w):
    routes=_routes12(b,s,a,w)
    homes=tuple(b.bases[s].values())
    p=b.workers[s][w][0]
    direct=next((r for r in routes if len(r[1])==_d12(p,homes)),None)
    if direct is None:return {},routes
    fast=_cmd12(b,s,a,w,direct[1][0])
    modes={'direct':(fast,direct[1],None)}
    alt=next((r for r in routes if r!=direct),None)
    if alt:modes['detour']=(_cmd12(b,s,a,w,alt[1][0]),alt[1],None)
    guard=_screen12(b,s,fast,w,direct[1])
    if guard:modes['clear']=(guard[0],direct[1],guard[1])
    return modes,routes


def _follow12(b,s,cmd,w,mode,guard,path):
    # Commit to a short prefix only while unblocked. If a threat cuts it,
    # recompute a safe homeward step or give the network full control.
    unit=b.workers[s].get(w)
    if not unit or unit[1]<60 or len(path)<2 or unit[0]!=path[0]:
        return cmd,()
    q=path[1]
    if q in _holes12(b,s,cmd,w) or (q not in b.bases[s].values() and any(
            k=='COLLECTOR' and h<=unit[1] and RING_DIST[q][x]<=1
            for x,h,k in b.workers[1-s].values())):
        routes=_routes12(b,s,cmd,w)
        if not routes:return cmd,()
        path=(unit[0],)+routes[0][1]
        q=path[1]
    out=_cmd12(b,s,cmd,w,q)
    if mode=='clear' and guard in b.workers[s]:
        screen=_screen12(b,s,out,w,path[1:])
        if screen and screen[1]==guard:out=screen[0]
    return out,path[1:]

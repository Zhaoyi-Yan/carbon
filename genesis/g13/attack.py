def _opportunity13(b,s,info):
    # Spare mobile workers already in the rival half. Don't pull back a
    # needed escort or send a distant worker across the entire board.
    homes,cols,foes,pressure,stock,light,exposed,fragile,stress=info
    if stress or b.step<38 or b.step>=282:return []
    enemy=b.bases[1-s].values()
    ready=[(u,p,c) for u,p,c in cols if c<=10 and _d12(p,enemy)<=3
           and (_d12(p,homes)>3 or not exposed)]
    if not ready or (light<2 and (fragile or exposed)):return []
    cargo=[h for q,h,k in b.workers[1-s].values() if k=='COLLECTOR']
    if sum(cargo)<220 or max(cargo,default=0)<70:return []
    return ready


def _raid13(b,s,a,info,pred):
    ready=_opportunity13(b,s,info)
    if not ready:return a
    e=1-s
    homes=tuple(b.bases[e].values())
    rival=[(u,x,c) for u,(x,c,k) in b.workers[e].items() if k=='COLLECTOR']
    scarce=(b.cash[e]<70 and len(b.trees[e])<=3) or sum(c<=15 for _,_,c in rival)<=1
    # Score coverage of the four entry cells to each depot. A diagonal
    # can contest two. Weight lanes by cargo, arrival time and open alternatives.
    gates=[]
    for h in homes:
        lane={q:.15 for q in NB4[h]}
        for u,p,c in rival:
            if c<35:continue
            d=RING_DIST[p][h]
            if d<=1 or d>_d12(p,homes)+1:continue
            near=[q for q in lane if RING_DIST[q][p]==d-1]
            strength=min(3.,c/85.)*(1. if d<=4 else 3.8/d)/(1+(d-_d12(p,homes)))
            for q in near:lane[q]+=strength/len(near)
        gates.append(lane)
    if not any(sum(l.values())>1. for l in gates):return a
    predicted={_dest12(b,e,u,pred):c for u,p,c in rival}
    def mask(z):
        return sum(1<<(4*i+j) for i,h in enumerate(homes)
                   for j,q in enumerate(NB4[h]) if RING_DIST[z][q]<=1)
    pool=[]
    fixed=0
    for u,p,c in info[1]:
        if c>10:continue
        ref=_dest12(b,s,u,a)
        if ((u,p,c) not in ready or (ref in predicted and predicted[ref]>c)
                or ref in b.bases[s].values() or (ref==p and b.carbon[p]>=55)):
            fixed|=mask(ref)
            continue
        occ=_holes12(b,s,a,u)
        opts=[(ref,mask(ref) if ref!=p or b.carbon[p]<20 else 0,0.)]
        for z in NB4[p]:
            if z==ref or z in occ or z in b.bases[s].values():continue
            if any(h<=c and RING_DIST[z][x]<=1 for _,x,h in rival):continue
            m=mask(z)
            if not m:continue
            # Preserve a likely immediate capture; avoid chasing a decoy
            # when the corresponding gate is already covered.
            value=1.6*min(2.,predicted.get(z,0.)/110.)-.44-.28*(ref==p)
            opts.append((z,m,value))
        if len(opts)>1:pool.append((u,opts))
        else:fixed|=opts[0][1]
    if not pool:return a
    utility={}
    def worth(m):
        if m not in utility:
            value=0.
            for i,lane in enumerate(gates):
                active=(m>>(4*i))&15
                value+=sum(min(2.,w) for j,w in enumerate(lane.values()) if active>>j&1)
                if active==15:value+=.65 if scarce else .22
            utility[m]=value*(1.22 if scarce else 1.)
        return utility[m]
    # Score pairs jointly, never double-counting a gate. Occupancy of
    # untouched workers and hire locations was reserved above.
    baseline=fixed
    for _,opts in pool:baseline|=opts[0][1]
    best=worth(baseline)+(.39 if scarce else .78)
    choice=()
    for i,(u,opts) in enumerate(pool):
        for j in range(i,len(pool)):
            v,other=pool[j]
            covered=fixed
            for k,(_,f) in enumerate(pool):
                if k!=i and k!=j:covered|=f[0][1]
            for z,m,x in opts[1:]:
                for r,n,y in (other[1:] if j!=i else [(None,0,0.)]):
                    if r==z:continue
                    val=worth(covered|m|n)+x+y
                    if val>best:
                        best=val
                        choice=((u,z),(v,r)) if r is not None else ((u,z),)
    if not choice:return a
    for u,z in choice:a=_cmd12(b,s,a,u,z)
    _G4_TRACE['attack']+=1
    return a

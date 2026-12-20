_G4_TRACE.update(stress=0,reserve=0,release=0,light=0,escape=0,attack=0)
_G13_PRED=None


def _info13(b,s):
    homes=tuple(b.bases[s].values())
    cols=[(u,p,c) for u,(p,c,k) in b.workers[s].items() if k=='COLLECTOR']
    foes=[p for p,c,k in b.workers[1-s].values() if k=='COLLECTOR' and c<=15]
    pressure=[sum(RING_DIST[p][h]<=2 for p in foes) for h in homes]
    stock=sum(c for _,_,c in cols)
    light=sum(c<=15 for _,_,c in cols)
    exposed=sum(pressure)>=3 or min(pressure)>0
    fragile=b.cash[s]<65 and len(b.trees[s])<=2
    distress=(stock>=280 and (exposed or (light<=1 and max(pressure)>0))
              and (fragile or (light<=1 and stock>=650)))
    return homes,cols,foes,pressure,stock,light,exposed,fragile,distress


def _fund13(b,s,a,info):
    homes,cols,foes,pressure,stock,light,exposed,fragile,stress=info
    if not fragile or not exposed or stock<185 or b.cash[s]<30:return a
    out=a.copy()
    cash=b.cash[s]
    # Keep one hire in reserve when the last two available screens are alive.
    # Release it for an empty defender while a depot is still accessible.
    need=light<=1 and len(b.workers[s])<10
    if need:
        free=[(pressure[i],bid) for i,(bid,q) in enumerate(b.bases[s].items())
              if all(_dest12(b,s,u,a)!=q for u in b.workers[s])]
        if free:
            bid=max(free)[1]
            for x in b.bases[s]:out.pop(x,None)
            out[bid]=REC_ACTIONS[1]
            _G4_TRACE['release']+=int(out!=a)
            return out
    for bid in b.bases[s]:
        if bid in out:
            if cash<60:out.pop(bid)
            else:cash-=30
    # Defer a discretionary new tree only if a safe move exists.
    forest={p for team in b.trees for p,age in team.values()}
    for u,(p,c,k) in b.workers[s].items():
        if k!='PLANTER' or u in out or p in forest or p in homes:continue
        cost=plant_price(b.to_players(),s)
        if cost>cash:continue
        if cash-cost>=30:
            cash-=cost
            continue
        occ=_holes12(b,s,out,u)
        safe=[q for q in NB4[p] if q not in occ and all(
              j!='COLLECTOR' or RING_DIST[x][q]>1 for x,y,j in b.workers[1-s].values())]
        if safe:out=_cmd12(b,s,out,u,max(safe,key=lambda q:sum(b.carbon[z] for z in NB4[q])))
    _G4_TRACE['reserve']+=int(out!=a)
    return out


def _keeper13(b,s,a,info):
    homes,cols,foes,pressure,stock,light,exposed,fragile,stress=info
    if not (stress or exposed and fragile and stock>=200) or not 0<light<=2:return a
    u,p,c=min(((u,p,c) for u,p,c in cols if c<=15),key=lambda x:(x[2]>0,_d12(x[1],homes),x[2]))
    q=_dest12(b,s,u,a)
    if q in homes or (q!=p and _d12(q,homes)<=2 and q not in foes):return a
    if q!=p and _d12(q,homes)<_d12(p,homes) and q not in foes:return a
    occ=_holes12(b,s,a,u)
    options=[]
    for z in NB4[p]:
        if z in occ:continue
        danger=sum(RING_DIST[z][x]<=1 for x in foes)
        if c and danger:continue
        score=-1.35*abs(_d12(z,homes)-1)-1.7*danger+1.5*(z in homes and c>0)
        options.append((score,z))
    if not options:return a
    out=_cmd12(b,s,a,u,max(options)[1])
    _G4_TRACE['light']+=int(out!=a)
    return out


def _break13(b,s,a,info,pred):
    homes,cols,foes,pressure,stock,light,exposed,fragile,stress=info
    if not stress:return a
    severe=stock>=600 and (light<=1 or b.cash[s]<30)
    danger=[(p,c) for p,c,k in b.workers[1-s].values() if k=='COLLECTOR']
    nextfoe={_dest12(b,1-s,u,pred):c for u,(p,c,k) in b.workers[1-s].items() if k=='COLLECTOR'}
    # Split the approach across depot entrances. Include a short, cheap
    # delivery rather than forcing the largest carrier through first.
    cand=[]
    for u,p,c in cols:
        d=_d12(p,homes)
        if c<20 or d<2 or _dest12(b,s,u,a) in homes:continue
        for h,n in zip(homes,pressure):
            if RING_DIST[p][h]>d+2:continue
            for g in NB4[h]:
                eta=RING_DIST[p][g]+1
                if eta>299-b.step:continue
                cover=sum(RING_DIST[x][g]<=1 for x,y in danger if y<=c)
                score=eta+.47*n+.93*cover+.002*c
                cand.append((score,u,p,c,h,g))
    out=a
    assigned=set()
    gates=set()
    fronts={}
    for _,u,p,c,h,g in sorted(cand):
        if u in assigned or g in gates or fronts.get(h,0)>=(2 if severe else 1):continue
        if len(assigned)>=(3 if severe else 2):break
        occ=_holes12(b,s,out,u)
        ref=_dest12(b,s,u,out)
        steps=[]
        for z in NB4[p]:
            if z in occ or RING_DIST[z][g]>=RING_DIST[p][g]:continue
            risk=sum(RING_DIST[x][z]<=1 for x,y in danger if y<=c)
            if nextfoe.get(z,_INF)<=c:continue
            # Only risk a contested entrance after cash and escort options run low.
            if risk and (not severe or z!=g or risk>1 or not pred):continue
            tail=sum(RING_DIST[x][z]<=2 for x,y in danger if y<=c)
            steps.append((1.5*(ref==z)-.6*tail-2.2*risk,z))
        if not steps:continue
        q=max(steps)[1]
        out=_cmd12(b,s,out,u,q)
        assigned.add(u)
        gates.add(g)
        fronts[h]=fronts.get(h,0)+1
    # Move an existing empty screen to the threatened flank of the convoy.
    if gates and light:
        bids=[]
        for u,p,c in cols:
            if c>0:continue
            occ=_holes12(b,s,out,u)
            for z in NB4[p]:
                if z in occ or z in gates:continue
                for g in sorted(gates):
                    if RING_DIST[z][g]>1:continue
                    hit=z in nextfoe
                    if hit or any(RING_DIST[z][x]<=1 for x in foes):
                        bids.append((2*hit+(z==_dest12(b,s,u,out)),u,z))
        if bids:
            _,u,z=max(bids)
            out=_cmd12(b,s,out,u,z)
    _G4_TRACE['escape']+=int(out!=a)
    return out


def _apply13(b,s,a,pred):
    global _G12_NEXT
    if not _G13_FLAGS or not 20<=b.step<=286 or not _valid(b,s,a):return a
    info=_info13(b,s)
    _G4_TRACE['stress']+=int(info[-1])
    cmd=a
    if _G13_FLAGS&1:cmd=_fund13(b,s,cmd,info)
    if _G13_FLAGS&2:cmd=_keeper13(b,s,cmd,info)
    if _G13_FLAGS&4:cmd=_break13(b,s,cmd,info,pred)
    if _G13_FLAGS&8 and not info[-1]:cmd=_raid13(b,s,cmd,info,pred)
    if not _valid(b,s,cmd):return a
    if cmd!=a and _G12_NEXT and cmd.get(_G12_NEXT[2])!=a.get(_G12_NEXT[2]):_G12_NEXT=None
    return cmd

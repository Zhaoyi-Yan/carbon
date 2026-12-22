"""Second pass, defined after the initial comparison. No fitting or policy searches."""
from collections import deque
from functools import lru_cache
from lanes import (D,ADJ,FLAGS,H,centers,fleet,routes,moving,pass_fraction,control,history_info)

@lru_cache(None)
def avoid(base,gate):
    """Shortest steps to the gate without passing through the enemy base."""
    d=[225]*225
    d[gate]=0
    queue=deque([gate])
    while queue:
        x=queue.popleft()
        for y in ADJ[x]:
            if y!=base and d[y]>d[x]+1:
                d[y]=d[x]+1
                queue.append(y)
    return tuple(d)

def ring(x,c,b,rivals):
    d=D[x][b]
    if d<=1:
        return (1.,0.,0.)
    active=[(q,v) for q,v in rivals.values() if v<=c]
    first=[n for n in ADJ[x] if D[n][b]==d-1 and all(D[n][q]>1 for q,v in active)]
    usable=[g for g in ADJ[b] if any(D[z][g]==d-2 for z in first)]
    if not usable:
        return (0.,1.,1.)
    lanes=[{q for q,v in active if (avoid(b,g)[q] if v==0 else D[q][g])<=d-1} for g in usable]
    count=min(map(len,lanes))
    if count==0:
        return (1.,0.,0.)
    crowd=min(3.,max(float(count),len(set.union(*lanes))/len(usable)))
    return (1.,min(1.,crowd/len(usable)),crowd)

def options(hist,i,u,x,c,enemies,trees,bases):
    # Identical to first pass. Keep the original destination fixed in each comparison.
    prev=hist[-2][i][2].get(u,(x,))[0]
    prev2=hist[-3][i][2].get(u,(prev,))[0]
    opts=[]
    for j in (2*i,2*i+1):
        b=bases[j]
        d=D[x][b]
        if d<=10:
            trend=(D[prev][b]-d)*.7+(D[prev2][b]-D[prev][b])*.3
            ready=min(.98,max(.08,.34+.34*trend+.24*min(1,c/100)+.11*(d<=2)))
            opts.append((d,j,ready,routes(x,c,b,enemies,trees)))
    for k,h in enumerate(H):
        cand=[]
        for d,j,r,path in opts:
            if d<=h:
                chance=(1-(1-r)*(.86**(h-d)))*(path+(1-path)*min(.52,.09*(h-d)))
                cand.append((chance*.87**(d-min(opts)[0]),-d,-j,chance))
        if cand:
            _,a,b,chance=max(cand)
            yield k,-a,-b,chance

def credit(state,speed,d,h,backup,stuck,marked):
    """Partial credit for reaching a temporary opening. No credit on an impossible deadline."""
    free,threat,crowd=state
    if (not free and h==d) or d<=1:
        return 0.
    value=.05+.30*speed+.15*backup+.09*(threat==0 and free)+.15*marked*speed
    if not free:
        value*=.6
    if stuck:
        value*=.60
    if crowd>1:
        value*=.65
    # Limit corrections to the middle horizon. Three-step large receipts had no systematic loss.
    return value*{3:.25,5:1.,10:.4}[h]

def predict2(hist):
    now=hist[-1]
    bases=centers(now)
    forecasts={n:[[0.]*4 for h in H] for n in ('old','gates','motion','final')}
    for i,p in enumerate(now):
        own=fleet(p)
        enemies=fleet(now[1-i])
        trees={q:50-age for q,age in now[1-i][3].values()}
        held,_=history_info(hist,i,bases[2*i:2*i+2])
        conditions={}
        for b in bases[2*i:2*i+2]:
            guards=[v for v,(y,z) in enemies.items() if D[y][b]<=1 and z<=10]
            if not guards:
                continue
            stock=sum(c for q,c in own.values() if D[q][b]<=4)
            pair=[v for v in guards if enemies[v][1]==0 and
                  any(z==0 and D[q][enemies[v][0]]<=2 for q,z in own.values())]
            persistent=all(any(D[q][b]<=1 and z<=10 for q,z in fleet(fr[1-i]).values()) for fr in hist[-3:])
            conditions[b]=stock,pair,persistent
        for u,(x,c) in own.items():
            if not c:
                continue
            for k,d,j,chance in options(hist,i,u,x,c,enemies,trees,bases):
                h=H[k]
                b=bases[j]
                gate=motion=total=1.
                if b in conditions and d>1:
                    stock,pair,persist=conditions[b]
                    speed=moving(hist,i,u,b)
                    state=ring(x,c,b,enemies)
                    gate=pass_fraction(state,d,h,speed,persist)
                    if pair and (d>=3 or h>d):
                        vacant=max(pass_fraction(ring(x,c,b,{w:a for w,a in enemies.items() if w!=v}),
                                   d,h,speed,False) for v in pair)
                        gate+=max(0.,vacant-gate)*(.35 if stock>=100 else .18)*min(1.,(h-1)/4.)
                    # Holding the same pressure with no opening shouldn't give a full arrival.
                    def amount(mark):
                        return gate+(1-gate)*credit(state,speed,d,h,bool(pair),persist,mark)
                    motion=amount(0.)
                    total=amount(held.get(u,0.)/c)
                for name,factor in zip(forecasts,(1.,gate,motion,total)):
                    assert 0.<=factor<=1.
                    forecasts[name][k][j]+=chance*c*factor
    return forecasts

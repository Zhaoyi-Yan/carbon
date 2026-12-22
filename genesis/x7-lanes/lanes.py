"""Observe players only. No actions (including own), future frames, IDs of strategies or outcomes."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(1,str(ROOT.parent/'x7-bank'))
from forecast import H,D,ADJ,BOX,centers,fleet,routes
NAMES=('old','half','lane','exchange','cargo','combined')
FLAGS=('pressed','direct','multiple','pair','recent','marked','persistent','stalled')
def delta_load(before,after,side):
    """Conservative evidence of loot and recent mutual disappearance. Only adjacent losses count."""
    current=fleet(after[side])
    last=fleet(before[side])
    enemy=fleet(before[1-side])
    gone={u:w for u,w in enemy.items() if u not in after[1-side][2]}
    seized={}
    drains={}
    for u,(x,c) in current.items():
        if c<=0 or u not in last:
            continue
        q,prev=last[u]
        remain=1.-.1*sum(age>1 and y in BOX[x] for y,age in after[1-side][3].values())
        drains[u]=remain
        # An unmoving worker could have harvested up to 30 even absent a collision.
        extra=c-prev*remain
        possible=extra-(30.*remain if x==q else 0.)
        if possible<=1.e-5:
            continue
        candidates=sum(z for y,z in gone.values() if D[y][x]<=1 and z>prev)
        if candidates>0:
            seized[u]=min(possible,candidates*remain)
    return drains,seized

def history_info(history,side,bases):
    # Follow only recently inferred captures on their surviving worker.
    held={}
    released=set()
    for before,after in zip(history,history[1:]):
        rates,gain=delta_load(before,after,side)
        held={u:min(after[side][2][u][1],held.get(u,0.)*rates[u]+gain.get(u,0.))
              for u in rates if u in held or u in gain}
    for before,after in zip(history[-3:],history[-2:]):
        gone=[[x for u,(x,c) in fleet(before[i]).items() if c==0 and u not in after[i][2]]
              for i in (side,1-side)]
        for b in bases:
            if any(D[y][b]<=2 and D[x][y]<=2 for x in gone[0] for y in gone[1]):
                released.add(b)
    return held,released

def moving(hist,i,u,b):
    points=[p[i][2][u][0] for p in hist[-4:] if u in p[i][2]]
    dist=[D[q][b] for q in points]
    speed=sum(w*(a-z) for w,a,z in zip((.55,.30,.15),dist[-2::-1],dist[:0:-1])) if len(dist)>1 else 0.
    return min(1.,max(0.,speed))

def control(x,c,b,foes):
    """First step and last-mile control. How many entry cells are reachable and contestable?"""
    d=D[x][b]
    if d<=1:
        return (1.,0.,0.)
    rivals=[y for y,v in foes.values() if v<=c]
    # Each gate is a distinct final approach reachable along at least one shortest path.
    gates=[g for g in ADJ[b] if D[x][g]==d-1]
    safe=[n for n in ADJ[x] if D[n][b]<d and not any(D[y][n]<=1 for y in rivals)]
    usable=[g for g in gates if any(D[n][g]==d-2 for n in safe)]
    if not usable:
        return (0.,1.,1.)
    # One mobile interceptor can choose a gate, but cannot occupy two simultaneously.
    reachable=[sum(D[y][g]<=d-1 for y in rivals) for g in usable]
    count=min(reachable)
    if not count:
        return (1.,0.,0.)
    # If every entry cell is covered, a near-term contest is more likely the longer a car needs.
    covering=sum(any(D[y][g]<=d-1 for g in usable) for y in rivals)
    crowd=min(3.,max(float(count),covering/len(usable)))
    return (1.,min(1.,crowd/len(usable)),crowd)

def pass_fraction(state,d,h,speed,persistent):
    free,threat,crowd=state
    wait=h-d
    if d<=1:
        return 1.
    if d==2 and free:
        return 1.
    # A missed deadline is likely if there is no safe first move or the entire last ring is guarded.
    intent=.25+.75*speed
    if not free:
        return min(.6,(.1+.055*wait)*(.6+.4*speed))*(.8 if persistent else 1.)
    if not threat:
        return min(1.,.64+.36*speed+.045*wait)
    keep=1./(1.+.60*threat+.43*crowd)
    if persistent:
        keep*=.8
    return min(1.,intent*keep+.035*wait/(1+.3*crowd))

def predict(history):
    assert 3<=len(history)<=7
    now=history[-1]
    bases=centers(now)
    flags=[{key:False for key in FLAGS} for _ in bases]
    amounts={name:[[0.]*4 for h in H] for name in NAMES}
    tags=[]
    for i,p in enumerate(now):
        own=fleet(p)
        enemies=fleet(now[1-i])
        trees={q:50-age for q,age in now[1-i][3].values()}
        slots=[2*i,2*i+1]
        held,released=history_info(history,i,[bases[j] for j in slots])
        def block(cars,b):
            return [u for u,(q,c) in cars.items() if c<=10 and D[q][b]<=1]
        vulnerable={}
        for j in slots:
            b=bases[j]
            guards=block(enemies,b)
            ready=sum(c for q,c in own.values() if D[q][b]<=4)
            pair=[v for v in guards if enemies[v][1]==0 and
                  any(c==0 and D[q][enemies[v][0]]<=2 for q,c in own.values())]
            vulnerable[j]=(pair,ready)
            flags[j].update(pressed=bool(guards),multiple=len(guards)>=2,
                pair=bool(pair),recent=b in released,
                persistent=all(block(fleet(frame[1-i]),b) for frame in history[-3:]),
                direct=any(c>0 and D[x][b]==1 for x,c in own.values()),
                stalled=any(c>=40 and 2<=D[x][b]<=5 and moving(history,i,u,b)<.1
                            for u,(x,c) in own.items()))
        for u,(x,c) in own.items():
            if c<=0:
                continue
            prev=history[-2][i][2].get(u,(x,))[0]
            prev2=history[-3][i][2].get(u,(prev,))[0]
            opts=[]
            for j in slots:
                b=bases[j]
                d=D[x][b]
                if d>10:
                    continue
                trend=(D[prev][b]-d)*.7+(D[prev2][b]-D[prev][b])*.3
                ready=min(.98,max(.08,.34+.34*trend+.24*min(1,c/100)+.11*(d<=2)))
                opts.append((d,j,ready,routes(x,c,b,enemies,trees)))
            if not opts:
                continue
            near=min(opts)[0]
            for k,h in enumerate(H):
                if near>h:
                    continue
                # Exact old assignment, so a discount cannot silently transfer to the second base.
                candidates=[]
                for d,j,r,route in opts:
                    if d<=h:
                        chance=(1-(1-r)*(.86**(h-d)))*(route+(1-route)*min(.52,.09*(h-d)))
                        candidates.append((chance*(.87**(d-near)),-d,-j,chance,route))
                _,neg,nj,chance,route=max(candidates)
                j=-nj
                b=bases[j]
                d=-neg
                flag=flags[j]
                lane=relief=1.
                if flag['pressed'] and d>1:
                    speed=moving(history,i,u,b)
                    state=control(x,c,b,enemies)
                    lane=relief=pass_fraction(state,d,h,speed,flag['persistent'])
                    pair,stock=vulnerable[j]
                    if pair and (d>=3 or h>d):
                        # Allow a partial clearing of one interceptor. Re-evaluate remaining coverage.
                        removal=max((pass_fraction(control(x,c,b,{w:y for w,y in enemies.items() if w!=v}),
                                         d,h,speed,False) for v in pair),default=lane)
                        blend=(.35 if stock>=100 else .18)*min(1.,(h-1)/4.)
                        relief=lane+blend*max(0.,removal-lane)
                if flag['recent'] and not flag['pressed'] and d<=4:
                    relief=1.+.12*(1.-chance)
                marked=held.get(u,0.)
                if marked>0 and h==5:
                    flag['marked']=True
                # Loot already visible on the board. Attribute it once, excluding ordinary harvest.
                # A new carrier near home often delivers before using the full nominal slack.
                target=(.94 if d<=3 else .78) * (1-.22/(1+h-d)) * (.45+.55*route)
                cashout=c*chance+marked*(target-chance)*.75
                if h==5:
                    tags.append((j,u,marked,chance*relief,
                                 (.25*chance+.75*target)*relief))
                estimates=dict(old=c*chance,half=c*chance*(.5 if flag['pressed'] else 1.),
                     lane=c*chance*lane,exchange=c*chance*relief,cargo=cashout*lane,
                     combined=cashout*relief)
                for name,v in estimates.items():
                    assert 0<=v<=c+.000001
                    amounts[name][k][j]+=v
    return amounts,flags,tags

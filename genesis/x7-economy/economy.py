"""Short-horizon cash estimates. Only one player's map view and public history enter predict()."""
import sys
from pathlib import Path
from collections import Counter
from statistics import mean
from math import exp
HERE=Path(__file__).resolve().parent
GEN=HERE.parent
sys.path.insert(1,str(GEN/'x7-lanes'))
from crossing import predict2
from lanes import D,ADJ,BOX,H,fleet,centers

def structure(p):
    return {x:(i,u,age) for i,a in enumerate(p) for u,(x,age) in a[3].items()}

def visible(p):
    return {x for q,c,k in p[2].values() for x in ([q] if k=='COLLECTOR' else ADJ[q])}

def ground(p,reported):
    """Separate recurring soil income from this step's drain on passing enemy cargo."""
    rev={u:float(reported[u][1]) for team in p for u in team[3]}
    for i in (0,1):
        trees={x:u for u,(x,age) in p[1-i][3].items() if age>1}
        for q,c in fleet(p[i]).values():
            if c<=0:
                continue
            nearby=[trees[x] for x in BOX[q] if x in trees]
            for u in nearby:
                rev[u]-=.1*c/(1-.1*len(nearby))
    return {u:max(0.,a) for u,a in rev.items()}

def observed(past,payouts,views,side):
    # Unknown cells do not become zero. No fields from the opponent's fogged map are used.
    soil={}
    for age,(p,view) in enumerate(zip(reversed(past),reversed(views))):
        for q in visible(p[side]):
            if q not in soil:
                soil[q]=min(100.,view[q]*(1.03**age))
    woods=structure(past[-1])
    for q in woods:
        soil[q]=0.
    rates=[ground(p,r) for p,r in zip(past[-4:],payouts[-4:])]
    for q,(i,u,age) in woods.items():
        samples=[r[u] for r in rates if u in r and r[u]>0]
        if not samples:
            continue
        # Neighbour sum implied by the last receipts. Do not overwrite directly seen cells.
        blank=[x for x in ADJ[q] if x not in soil]
        if blank:
            rest=max(0.,mean(samples)/.0375-sum(soil.get(x,0.) for x in ADJ[q]))
            for x in blank:
                soil[x]=min(100.,rest/len(blank))
    return soil,rates

def purchase(p):
    return 20+5*1.235**sum(age<50 for pl in p for q,age in pl[3].values())

def workers(past,i,soil,h):
    p=past[-1]
    us,them=p[i],p[1-i]
    enemies=fleet(them)
    recent=sum(len(set(l[i][2])-set(r[i][2])) for l,r in zip(past,past[1:]))
    at_risk=recent/max(1,sum(len(pl[i][2]) for pl in past[:-1]))
    deaths=days=new=0.
    for u,(q,c,k) in us[2].items():
        planter=k=='PLANTER'
        danger=[D[q][y] for y,b in enemies.values() if planter or b<=c]
        close=sum(d<=2 for d in danger)
        open_cells=sum(all(D[x][y]>1 or (not planter and b>c) for y,b in enemies.values())
                       for x in ADJ[q]+[q])
        eta=min(D[q][b] for b in us[1].values())
        front=min(D[q][b] for b in them[1].values())
        # An empty collector contesting the enemy base may be traded for another empty.
        immediate=(.02+.065*min(close,3)+.18*(open_cells==0)+.07*(front<=2 and not c)) if close else .005
        hazard=.008+.43*min(at_risk,.14)+.025*(min(danger,default=12)<=3)
        if not planter and c>0 and eta==1:
            immediate*=.25
        loss=1-(1-immediate)*(1-hazard)**(h-1)
        deaths+=loss
        days+=sum((1-immediate)*(1-hazard)**j for j in range(h))
        # Existing carbon has already been valued by the frozen X7 transport estimator.
        # Credit only additional harvest with time to collect and travel in this window.
        if planter or eta>=h:
            continue
        previous=past[-2][i][2].get(u,(q,0.,k))[0]
        waiting=previous==q
        stock=soil.get(q,0. if eta==0 else 16.)
        limit=min(3,h-eta)
        gain=stock*(1-.7**limit)
        if eta==0 and h>=3:
            gain=6.
        pressure=sum(z<=10 and min(D[y][b] for b in us[1].values())<=1 for y,z in enemies.values())
        harvest=(.68 if waiting else .40)*(.25 if c>=100 else .75 if c>=25 else 1.)
        new+=gain*harvest*(1-loss)*(.96 if h-eta>=2 else .65)*(.58**min(2,pressure))
    return deaths,days,new

def trees(past,soil,rates,h,t):
    p=past[-1]
    woods=structure(p)
    planters=[[(u,x) for u,(x,c,k) in pl[2].items() if k=='PLANTER'] for pl in p]
    cols=list(map(fleet,p))
    gross=[0.,0.]
    cost=[0.,0.]
    lost=[0.,0.]
    busy=Counter()
    price=purchase(p)
    # One likely target per planter. A tree cannot be seized by several units in one step.
    threats={}
    for j in (0,1):
        for worker,x in planters[j]:
            prev=past[-2][j][2].get(worker,(x,))[0]
            choices=[]
            for q,(owner,u,age) in woods.items():
                d=D[x][q]
                if owner==j or d+1>min(h,50-age):
                    continue
                defended=any(D[y][q]<=d+1 for y,z in cols[owner].values())
                approach=D[prev][q]>d
                risk=(.92 if d==0 else (.57 if approach else .24)*.63**(d-1))
                risk*=(.40 if defended else 1.)*min(1.,(50-age-d)/10)
                if p[j][0]<20:
                    risk*=.55 if d else .10
                choices.append((risk,q,d+1))
            if choices:
                chance,q,start=max(choices)
                if chance>threats.get(q,(0,))[0]:
                    threats[q]=chance,start
                busy[worker]=chance
    proposed=[0.,0.]
    for q,(i,u,age) in woods.items():
        live=min(h,50-age)
        if live<=0:
            continue
        yield0=.0375*sum(soil.get(x,18.) for x in ADJ[q])
        samples=[r[u] for r in rates if u in r and r[u]>.001]
        if samples:
            yield0=.8*mean(samples[-3:])+.2*yield0
        p_take,start=threats.get(q,(0.,h+1))
        lost[i]+=p_take
        cost[1-i]+=20*p_take
        passing=sum(c*.1 for y,c in cols[1-i].values() if y in BOX[q])
        adj=[x for x in ADJ[q] if x not in woods]
        count=mean([sum(n in woods for n in ADJ[x]) for x in adj]) if adj else 1
        for j in range(1,live+1):
            rate=yield0*(1-.0375*count)**j
            change=p_take if j>=start else 0.
            gross[i]+=(1-change)*(rate+passing*.47**j)
            gross[1-i]+=change*rate
    for i in (0,1):
        fee=price if p[i][3] else 20.
        # A plausible new investment must be affordable, productive and safe to execute.
        for u,q in planters[i]:
            sites=[]
            for x in [q,*ADJ[q]]:
                if x in woods or x in centers(p):
                    continue
                delay=1+int(x!=q)
                rate=.0375*sum(soil.get(y,18.) for y in ADJ[x])
                protection=.42 if any(D[y][x]<=delay for y,c in cols[1-i].values()) else 1.
                sites.append((rate*protection/(1+.35*(delay-1)),rate,delay))
            if not sites:
                continue
            merit,rate,delay=max(sites)
            chance=min(1.,merit*min(21,max(0,299-t-delay))/max(fee,1.))*(1-busy[u])*min(1.,h/5)
            chance*=.78 if p[i][0]>=fee else .28
            cost[i]+=chance*fee
            proposed[i]+=chance*rate*sum(.9625**j for j in range(1,h-delay+1))
    return gross,cost,lost,proposed

def predict(past,payouts,views,side,t):
    assert len(past)==len(payouts)==len(views)==7 and t<=296
    p=past[-1]
    soil,rates=observed(past,payouts,views,side)
    bank=predict2(past)['final']
    out=[]
    for key,h in enumerate(H):
        if t+h>299:
            break
        gross,cost,lost,proposed=trees(past,soil,rates,h,t)
        v=[]
        for i in (0,1):
            due=sum(bank[key][2*i:2*i+2])
            deaths,days,fresh=workers(past,i,soil,h)
            vacancies=10-len(p[i][2])
            demand=min(2*h,vacancies+deaths*(h-1)/h)
            # Current cash may fund a hire immediately. Later revenue can be spent only after arrival.
            spendable=p[i][0]+(1-1/h)*(.72*due+.75*gross[i])
            target=30*demand*(.94 if t+h<=285 else max(0.,(299-t-h)/14))
            hire=min(target,spendable)
            invest=min(cost[i],max(0.,spendable-hire))
            if t+h>285:
                invest*=max(0.,(299-t-h)/14)
            # The same future coins cannot fund both a recruit and a planting.
            gross[i]+=proposed[i]*invest/max(cost[i],.001)
            tree=gross[i]-invest
            v.append(dict(bank=due,tree=tree,gross=gross[i],invest=invest,hire=hire,
                          deaths=deaths,days=days,fresh=fresh,lost=lost[i],
                          live=len(p[i][2])-deaths+hire/30,net=due+fresh+tree-hire))
        out.append(v)
    return out

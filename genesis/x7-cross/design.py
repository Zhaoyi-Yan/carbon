"""Find opportunities based only on the pre-action state and the actor's current order."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'x7-study'))
from core import (read,write,records,begin,advance,SEED,dist,step,sha,benchmark,
                  finger,idgen,both,XHASH,KHASH)
from source6 import mapkey
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

ROOT=HERE.parent
OUT=HERE/'evidence'
FROZEN=read(ROOT/'gx/evidence/schedule.json')
REF=read(ROOT/'gx7/evidence/schedule.json')['entries']
VERSIONS={k:FROZEN['public'][k]['sha256'] for k in ('Deepseek','Seaborgium')}
VERSIONS.update(G4=FROZEN['baseline']['sha256'],G6=REF['G6']['sha256'],Tingchao=KHASH)
OPPS=('Tingchao','G4','G6','Deepseek','Seaborgium')
SOURCES=['gx/evidence/actions.jsonl.gz']+[f'gx{n}/evidence/holdout.jsonl.gz' for n in (4,5,6,7)]
DIRS=('UP','RIGHT','DOWN','LEFT')
ARMS={'reserve':['original','reserve'],'restore':['original','restore'],
      'press':['original','press'],'convoy':['original','lead','pair']}
DEPTH=4

def games():
    for f in SOURCES:
        for j,g in enumerate(records(ROOT/f)):
            if g['seed']==SEED or g['status']!='completed':
                continue
            # Only one actor per game. If G4 played a public strategy, take G4's seat.
            foe=next((k for k in reversed(OPPS) if any(p["name"]==k for p in g["players"])),None)
            if foe is None:
                continue
            seat=next(i for i,p in enumerate(g['players']) if p['name']!=foe)
            assert g['players'][1-seat]['sha256']==VERSIONS[foe]
            yield (f,j,foe,seat,g)

def carriers(p,lo=0):
    return [(u,q,c) for u,(q,c,k) in p[2].items() if k=='COLLECTOR' and c>=lo]

def near(p,b):
    return sum(c<=10 and dist(q,b)==1 for _,q,c in carriers(p))

def moves(p,a,u,target,foe,block=False):
    """Never introduce friendly conflicts. Reject occupied landings including planned hires."""
    q,c,_=p[2][u]
    busy={step(x,a.get(w)) for w,(x,_,_) in p[2].items() if u!=w}
    busy.update(x for k,x in p[1].items() if k in a)
    options=[]
    for d in DIRS+((None,) if block else ()):
        x=step(q,d)
        if x in busy or x in foe[1].values():
            continue
        if not block and dist(x,target)>=dist(q,target):
            continue
        risk=sum(z<=c and dist(y,x)<=1 for _,y,z in carriers(foe)) if x!=target else 0
        options.append((d,x,risk))
    return options

def run_one(p,a,u,target,f):
    opts=moves(p,a,u,target,f)
    if opts:
        return min(opts,key=lambda r:(r[2],r[0]!=a.get(u)))[0]
    return a.get(u)

def interdict(p,a,u,target,f):
    # Occupy the approach adjacent to the base, never the base itself.
    opts=moves(p,a,u,target,f,True)
    threats=[(y,z) for _,y,z in carriers(f,20) if dist(y,target)<=5]
    def key(opt):
        d,x,risk=opt
        intercepted=sum(z/(1+dist(x,y)) for y,z in threats
                        if dist(x,y)+dist(x,target)==dist(y,target))
        # Adjacent empty collectors must usually move to stay empty.
        return dist(x,target),-intercepted,risk,d is None,d!=a.get(u)
    return min(opts,key=key)[0] if opts else a.get(u)

def setmove(a,u,d):
    if d is None:
        a.pop(u,None)
    else:
        a[u]=d

def intervene(case,arm,j,p,f,proposed):
    a=proposed.copy()
    if arm=='original':
        return a
    if arm=='reserve':
        if j<8:
            cash=p[0]
            for b in p[1]:
                if b in a:
                    if cash<50:
                        del a[b]
                    else:
                        cash-=30
        return a
    target=case['base']
    u=case['units'][0]
    if arm=='press':
        if j<6 and u in p[2] and p[2][u][1]<=10:
            setmove(a,u,interdict(p,a,u,target,f))
        return a
    if arm=='restore' and (p[0]>=20 or p[3]):
        return a
    def live(v):
        return v in p[2] and p[2][v][1]>0
    if j<6 and live(u):
        setmove(a,u,run_one(p,a,u,target,f))
    if arm=='pair' and j<6:
        v=case['units'][1]
        if live(v):
            # Keep lead's order; delay a simultaneous arrival, use a different approach if tied.
            q=p[2][v][0]
            if live(u):
                dest=step(p[2][u][0],a.get(u))
                opts=moves(p,a,v,target,f)
                if dist(q,target)<=dist(dest,target)+1 and not any(
                    step(x,a.get(w))==q for w,(x,_,_) in p[2].items() if w!=v):
                    if not any(dist(y,q)<=1 and z<=p[2][v][1] for _,y,z in carriers(f)):
                        opts.append((None,q,0))
                if opts:
                    def key(r):
                        d,x,risk=r
                        return (int(dist(x,target)<=dist(dest,target)),risk,
                                -dist(x,dest),d!=a.get(v))
                    setmove(a,v,min(opts,key=key)[0])
            else:
                setmove(a,v,run_one(p,a,v,target,f))
    return a

def available(t,p,f,a):
    cash,bases,w,trees=p
    def closest(q):
        b=min(bases.values(),key=lambda x:dist(q,x))
        return dist(q,b),b
    if t<=150:
        if (30<=cash<50 and any(k in a for k in bases) and len(w)<10
            and sum(50-age for q,age in trees.values())<=12 and len(trees)<=1
            and not any(step(q,a.get(u)) in bases.values() for u,q,c in carriers(p,1))):
            yield dict(test='reserve',units=[],base=None)
        if not trees and cash<20:
            routes=sorted((closest(q)[0],c,u,closest(q)[1]) for u,q,c in carriers(p,20-cash)
                          if closest(q)[0]<=6)
            if routes:
                _,_,u,b=routes[0]
                if run_one(p,a,u,b,f)!=a.get(u):
                    yield dict(test='restore',units=[u],base=b)
    if t<45:
        return
    for b in f[1].values():
        if near(p,b) or not any(2<=dist(q,b)<=4 and dist(q,b)==min(dist(q,x) for x in f[1].values())
                                for _,q,c in carriers(f,40)):
            continue
        if any(dist(step(q,a.get(u)),b)<=1 for u,q,c in carriers(p) if c<=10):
            continue
        for u,q,c in carriers(p):
            if c<=10 and dist(q,b)==2:
                d=interdict(p,a,u,b,f)
                if dist(step(q,d),b)==1:
                    yield dict(test='press',units=[u],base=b)
    for b in bases.values():
        if not near(f,b):
            continue
        rows=sorted((dist(q,b),c,u) for u,q,c in carriers(p,20)
                    if closest(q)[1]==b and 2<=dist(q,b)<=5)
        if len(rows)>=2:
            u=rows[0][2]
            v=rows[1][2]
            c=dict(test='convoy',units=[u,v],base=b)
            # Demand a real, distinct first action in all three arms.
            a1=intervene(c,'lead',0,p,f,a)
            a2=intervene(c,'pair',0,p,f,a)
            if a!=a1 and a1!=a2:
                yield c

def scan(job):
    file,index,foe,seat,g=job
    s,e,v=begin(g['seed'])
    layout=mapkey(s[0].observation)
    found={}
    for t,(actions,post) in enumerate(g['actions_and_post_cash']):
        if t>230:
            break
        if t>=30:
            ps=s[0].observation.players
            p,f=ps[seat],ps[1-seat]
            for candidate in available(t,p,f,actions[seat]):
                key=candidate['test']
                if key not in found:
                    found[key]=dict(**candidate,seed=g['seed'],layout=layout,actor=g['players'][seat]['name'],
                                    foe=foe,seat=seat,t=t,file=file,index=index)
        if len(found)==4:
            break
        advance(s,e,v,actions,post)
    return list(found.values())

if __name__=='__main__':
    inputs=list(games())
    print(len(inputs))
    with ProcessPoolExecutor(5) as pool:
        items=[a for group in pool.map(scan,inputs,chunksize=3) for a in group]
    write(Path(sys.argv[1]),items)
    for key in ARMS:
        print(key,[(op,len(set(x['layout'] for x in items if x['test']==key and x['foe']==op))) for op in OPPS])

def select(items):
    # Match the two liquidity windows to the previous map. Allocate scarce openings first.
    # Seaborgium has just one qualifying map for both windows, use a second K map for restore.
    plan=[
        ('reserve','Seaborgium',0),('reserve','G6',1),('reserve','G4',0),('reserve','Tingchao',1),
        ('restore','G6',1),('restore','G4',0),('restore','Tingchao',0),('restore','Tingchao',1)]
    for test,b in [('press',0),('convoy',1)]:
        plan.extend((test,foe,(j+b)%2) for j,foe in enumerate(OPPS))
    picked=[]
    for test,foe,seat in plan:
        candidates=[x for x in items if x['test']==test and x['foe']==foe
                    and all(x['layout']!=a['layout'] for a in picked)]
        t0=dict(reserve=55,restore=64,press=85,convoy=120)[test]
        x=min(candidates,key=lambda x:(x['seat']!=seat,abs(x['t']-t0)>30,x['actor']!='X7',abs(x['t']-t0),
                                      x['seed'],x['file'],x['index']))
        picked.append(dict(id=len(picked)+1,**x))
    assert len({a['layout'] for a in picked})==len({a['seed'] for a in picked})==18
    return dict(cases=picked,arms=ARMS,versions=dict(X7=XHASH,**VERSIONS),
                sources={f:sha(ROOT/f) for f in SOURCES},
                baselines={'G4':FROZEN['baseline'],'G6':REF['G6']},
                depth=DEPTH,checkpoints=[10,20,30],excluded=SEED,
                first='observed joint move except designated own deviations; no later archived orders',
                later='X7 vs original opponent; both replan with own views; fixed depth, timers off',
                per_opponent={a:dict(Counter(x['foe'] for x in items if x['test']==a)) for a in ARMS},
                all_opportunities=hashlib.sha256(str(sorted(tuple(sorted((k,str(v)) for k,v in x.items())
                                                   for x in items))).encode()).hexdigest())

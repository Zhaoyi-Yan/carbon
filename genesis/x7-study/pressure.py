"""Counterfactual opponent constraint, for causal diagnosis only. Not a playable X7 move."""
from core import *
import forks as f
from concurrent.futures import ProcessPoolExecutor

ARMS=('recorded','clear')
TURNS=[64,63]
PLAN=dict(start=TURNS,seed=SEED,depths=[3,5],horizon=20,policy=XHASH,foe=KHASH,
          change='On the first 6 transitions, divert opposing collectors carrying at most 10 that would end '
                 'adjacent to or on an X7 base. Prefer vacant exits toward their own home. No X7 orders used.',
          control='Identical X7 first action. Both players replan from the next observation.',
          limit='Opponent availability intervention, not a proposed action for X7. Other contact also changes.')


def redirect(arm,t,s,i,acts):
    if arm=='recorded' or t>=TURNS[i]+6:
        return
    p=s[0].observation.players
    blocked=list(p[i][1].values())
    target=list(p[1-i][1].values())
    workers=p[1-i][2]
    a=acts[1-i]
    def near(q):
        return min(dist(q,b) for b in blocked)<=1
    dest={k:step(q,a.get(k)) for k,(q,c,w) in workers.items()}
    occupied=Counter(dest.values())
    for k,b in p[1-i][1].items():
        if k in a:
            occupied[b]+=1
    for k,(q,c,w) in workers.items():
        if c>10 or w!='COLLECTOR' or not near(dest[k]):
            continue
        choices=[]
        for j,d in enumerate(['UP','RIGHT','DOWN','LEFT',None]):
            x=step(q,d)
            if near(x) or occupied[x]:
                continue
            choices.append((min(dist(x,b) for b in target),j,x,d))
        if not choices:
            continue
        _,_,x,d=min(choices)
        occupied[dest[k]]-=1
        occupied[x]+=1
        if d is None:
            a.pop(k,None)
        else:
            a[k]=d


def configure(i):
    f.OTHER=True
    f.T=TURNS[i]
    f.LENGTH=20
    f.ARMS=ARMS
    f.modify=redirect


def run(job):
    configure(job[0])
    return f.run(job)


def audit(folder):
    games=lookup()
    assert read(folder/'pressure-plan.json')==PLAN
    data=list(records(folder/'pressure.jsonl.gz'))
    assert [(r['seat'],r['depth'],r['arm']) for r in data]==[(i,d,k) for i in (0,1) for d in f.DEPTHS for k in ARMS]
    rows=[]
    for r in data:
        i=r['seat']
        configure(i)
        out=f.parse(r,games[i])
        rows.append(out)
        s,e,v=begin(SEED)
        for t in range(TURNS[i]):
            advance(s,e,v,*games[i]['actions_and_post_cash'][t])
        occupied=0
        for j,(o,m,override) in enumerate(r['steps'][:6]):
            p=advance(s,e,v,o,m)
            occupied+=sum(any(dist(b,q)<=1 and k=='COLLECTOR' and c<=10 for q,c,k in p[1-i][2].values())
                          for b in p[i][1].values())
        out['pressured_base_turns']=occupied
        ref=next(a for a in rows if (a['seat'],a['depth'],a['arm'])==(i,r['depth'],'recorded'))
        for t,p in out['points'].items():
            p['relative']=round(p['margin']-ref['points'][t]['margin'],2)
    return rows


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--verify' not in sys.argv:
        paths=list(map(Path,sys.argv[2:]))
        write(folder/'pressure-plan.json',PLAN)
        assert not (folder/'pressure.jsonl.gz').exists()
        with ProcessPoolExecutor(4) as pool:
            results=list(pool.map(run,[(i,d,paths) for i in (0,1) for d in f.DEPTHS]))
        with gzip.GzipFile(str(folder/'pressure.jsonl.gz'),'wb',mtime=0) as stream:
            for branch in results:
                for r in branch:
                    stream.write(json.dumps(r,separators=(',',':')).encode()+b'\n')
    rows=audit(folder)
    if '--verify' in sys.argv:
        assert read(folder/'pressure.json')==rows
    else:
        write(folder/'pressure.json',rows)
    for r in rows:
        p=r['points']
        print(r['seat'],r['depth'],r['arm'],r['pressured_base_turns'],[p[str(j)]['teams'][0]['bank'] for j in (10,20)],
              p['20']['teams'][0]['dry'],p['20']['relative'])

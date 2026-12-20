"""Choose high-pressure and counter-pressure roots without looking at subsequent results."""
from forks13 import *
from collections import defaultdict


def sample(out,base):
    with TemporaryDirectory() as tmp:
        f=Path(tmp)/'temp.py'
        build(base,f)
        v=benchmark.load_strategy('screen13',f,source=f.read_bytes())
    by=defaultdict(list)
    for key,g in index().items():
        seed,s,opp=key
        if seed==CASE:continue
        st,env=benchmark.new_game(seed,300)
        best={}
        for t,(moves,cash) in enumerate(g['actions_and_post_cash']):
            if t>240:break
            if t>=38:
                b=v.SimState.from_obs(benchmark.observe(st,s,t))
                info=v._info13(b,s)
                h,cols,foes,press,stock,light,exposed,fragile,stress=info
                scores={}
                if (stress or exposed and fragile and stock>=185):
                    scores['defense']=min(stock/300.,3)+.6*min(press)+.25*sum(press)+2*stress+fragile
                ready=v._opportunity13(b,s,info)
                if ready and not exposed:
                    r=v._info13(b,1-s)
                    scores['attack']=min(3.,r[4]/250.)+.55*min(len(ready),3)+min(r[3])*.4+1.3*r[7]+(r[5]<=2)
                for group,x in scores.items():
                    if group not in best or x>best[group][0]:best[group]=(x,t)
            assert advance(st,env,moves)==cash
        for group,(x,t) in best.items():by[group,opp,s].append((x,key,t))
    choices=[]
    # Maximum three roots per opponent, seat and stratum. Allocate distinct
    # games to the two strata, taking the scarcer defensive opportunities first.
    unavailable=set()
    for group in ('defense','attack'):
        for opp in ('G4','G6'):
            for s in (0,1):
                opts=[z for z in sorted(by[group,opp,s],reverse=True) if z[1] not in unavailable]
                for score,key,t in opts[:3]:
                    choices.append(dict(group=group,key=key,t=t,score=score))
                    unavailable.add(key)
    return json.loads(json.dumps(choices))


def report(out,choices,prefix):
    raw=json.loads((out/(prefix+'.json')).read_bytes())['rows']
    report={}
    for group in ('defense','attack','all'):
        ix=[i for i,c in enumerate(choices) if c['group']==group or group=='all']
        stats={}
        for k,name in enumerate(ARMS):
            pairs=[(raw[i*4+k],raw[i*4]) for i in ix]
            changes=[a['margin24']-b['margin24'] for a,b in pairs]
            stats[name]=dict(roots=len(ix),affected=sum(a['changes']>0 for a,b in pairs),
                better=sum(x>0 for x in changes),worse=sum(x<0 for x in changes),
                **{field:round(mean(a[field]-b[field] for a,b in pairs),3) for field in
                ('margin10','margin24','net24','own','enemy','own_lost','enemy_lost','low','enemy_low')})
        report[group]=stats
    return report


if __name__=='__main__':
    out=Path(sys.argv[1])
    paths=list(map(Path,sys.argv[2:5]))
    verify='--verify' in sys.argv
    chosen=sample(out,paths[2])
    file=out/'selection.json'
    if file.exists() or verify:assert chosen==json.loads(file.read_bytes())
    else:write(file,chosen)
    if '--select' in sys.argv:
        print({label:sum(z['group']==label for z in chosen) for label in ('defense','attack')})
        sys.exit()
    prefix='guarded' if '--guarded' in sys.argv else 'arms'
    batch(out,paths,prefix,[(r['key'],r['t']) for r in chosen],ARMS,24,verify)
    summary=report(out,chosen,prefix)
    path=out/('ablation.json' if prefix=='arms' else 'guarded-ablation.json')
    if verify:assert summary==json.loads(path.read_bytes())
    else:write(path,summary)

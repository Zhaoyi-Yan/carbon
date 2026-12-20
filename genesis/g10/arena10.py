"""A single sealed cross-play batch. No summaries before all 80 actions logs exist."""
from common10 import *
import multiprocessing as mp
import statistics
from concurrent.futures import ProcessPoolExecutor,as_completed
from protocol10 import TEST
from arena import parse_strategies,run_game
from analyze import audit
from review7 import breakdown
from bundle10 import export
from tempfile import TemporaryDirectory


def sealed(folder,paths):
    check(paths)
    spec=json.loads((folder/'protocol.json').read_bytes())
    assert spec['seeds']==TEST and spec['baselines']==HASH and spec['tags']==TAGS
    candidate=folder/'Genesis-G10.py'
    profile=json.loads((folder/'memory.json').read_bytes())
    assert profile['sha256']==digest(candidate) and profile['steps']==299
    assert profile['load_s']<20 and profile['end']['peak_mib']<512 and not profile['slow']
    with TemporaryDirectory() as tmp:
        build=export(paths[1],folder,STAGES,Path(tmp)/'entry.py')
    assert build['sha256']==digest(candidate) and build['bytes']==candidate.stat().st_size<10_000_000
    roster={a.name:a for a in parse_strategies([f'G10={candidate}',f'G4={paths[0]}',f'G6={paths[1]}'])}
    assert not set(TEST).intersection(g['seed'] for g in json.loads((folder/'manifest.json').read_bytes()))
    spec.update(candidate=build,protocol=digest(folder/'protocol.json'),network=digest(folder/'value3.npz'))
    target=folder/'schedule.json'
    if target.exists():
        assert spec==json.loads(target.read_bytes())
    else:
        write(target,spec)
    return roster,spec


def keys(spec):
    return [(opp,seed,seat) for opp in spec['opponents'] for seed in TEST for seat in (0,1)]


def arena(folder,paths):
    roster,spec=sealed(folder,paths)
    cache=folder/'completed'
    cache.mkdir(exist_ok=True)
    jobs=keys(spec)
    random.Random(361028).shuffle(jobs)
    def target(opp,seed,side):
        return cache/f'{opp}_{seed}_{side}.json'
    with ProcessPoolExecutor(spec['jobs'],mp_context=mp.get_context('spawn')) as pool:
        todo={}
        for key in jobs:
            opp,seed,seat=key
            path=target(*key)
            if path.exists():
                continue
            seats=(roster['G10'],roster[opp])[::1-2*seat]
            todo[pool.submit(run_game,(seats,seed,300,True))]=path
        for future in as_completed(todo):
            path=todo[future]
            path.with_suffix('.tmp').write_text(json.dumps(future.result(),allow_nan=False))
            path.with_suffix('.tmp').replace(path)
    logs=[json.loads(target(*k).read_bytes()) for k in keys(spec)]
    assert len(logs)==80
    packed(folder/'actions.jsonl.gz',logs)


def summarize(rows):
    pairs=[]
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['seed']==b['seed'] and a['seat']==0 and b['seat']==1
        a['counted']=b['counted']=a['full'] and b['full']
        if a['counted']:
            pairs.append([a['seed'],a['margin'],b['margin']])
    full=[r for r in rows if r['counted']]
    def stats(group):
        return dict(n=len(group),wins=sum(r['win'] for r in group),draws=sum(r['draw'] for r in group),
                    mean=round(statistics.mean(r['margin'] for r in group),2) if group else None)
    seats=[stats([r for r in full if r['seat']==s]) for s in (0,1)]
    times=[]
    for i in (0,1):
        group=[r['players'][r['seat']^i] for r in rows]
        times.append(dict(slow=sum(p.get('slow_steps',0) for p in group),
                     mean_ms=round(1000*sum(p.get('total_act_seconds',0) for p in group)/max(1,sum(p.get('calls',0) for p in group)),3),
                     max_ms=round(1000*max(p.get('max_act_seconds',0) for p in group),3)))
    positive=sum(a+b>0 for _,a,b in pairs)
    stable=(len(full)==40 and stats(full)['wins']>=27 and min(a['wins'] for a in seats)>10
            and positive>=15 and stats(full)['mean']>0 and times[0]['slow']==0)
    summary=dict(paired=stats(full),seats=seats,positive_maps=positive,stable=stable,times=times,
              early=sum(r['status']=='completed' and not r['full'] for r in rows),
              faults=sum(r['status']!='completed' for r in rows),
              swept=sum(min(a,b)>0 for _,a,b in pairs),swept_against=sum(max(a,b)<0 for _,a,b in pairs))
    if pairs:
        scores=np.array([p[1:] for p in pairs])
        samples=scores[np.random.default_rng(301123).integers(0,len(scores),(30000,len(scores)))]
        summary['map_ci95']={k:np.round(np.quantile(arr.mean((1,2)),[.025,.975]),4).tolist()
                        for k,arr in (('wins',samples>0),('margin',samples))}
        summary['periods']=breakdown(json.loads(json.dumps(full)))
    return dict(summary=summary,pairs=pairs,rows=rows)


def report(folder):
    spec=json.loads((folder/'schedule.json').read_bytes())
    assert spec['seeds']==TEST and spec['protocol']==digest(folder/'protocol.json')
    assert spec['baselines']==HASH and spec['tags']==TAGS and spec['network']==digest(folder/'value3.npz')
    logs=readlog(folder/'actions.jsonl.gz')
    assert len(logs)==80
    items=[(g,spec['candidate']['sha256'],HASH[opp]) for g,(opp,_,_) in zip(logs,keys(spec))]
    by={k:[] for k in spec['opponents']}
    maps=dict(zip(TEST,spec['layouts']))
    with ProcessPoolExecutor(5) as p:
        for key,r in zip(keys(spec),p.map(audit,items),strict=True):
            opp,seed,s=key
            assert (seed,s,maps[seed])==(r['seed'],r['seat'],r['layout'])
            by[opp].append(r)
    result={k:summarize(rs) for k,rs in by.items()}
    result['passed']=all(x['summary']['stable'] for x in result.values())
    return result


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--verify' not in sys.argv and '--report' not in sys.argv:
        arena(folder,list(map(Path,sys.argv[2:6])))
    results=report(folder)
    if '--verify' in sys.argv:
        assert json.loads(json.dumps(results))==json.loads((folder/'results.json').read_bytes())
    else:
        write(folder/'results.json',results)
    print('Verified all 80 game records.')

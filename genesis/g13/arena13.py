"""Single sealed batch of 80 games, no score inspection during collection."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
from tempfile import TemporaryDirectory
from common13 import *
from bundle13 import build
from arena10 import summarize
from arena import parse_strategies,run_game
from analyze import audit
import arena11

SEEDS=SEEDS13
BAR='For EACH baseline: 40 completed 299-step games, >=27 wins, >10 wins per seat, >=15 positive pairs, positive mean margin, no G13 steps above 1s.'


def fresh():
    prior=arena11.SEEDS,arena11.HERE11
    try:
        arena11.SEEDS,arena11.HERE11=SEEDS,HERE13
        layouts=arena11.fresh()
    finally:
        arena11.SEEDS,arena11.HERE11=prior
    for path in (PRE/'schedule.json',E12/'schedule.json',E12/'open-schedule.json'):
        data=json.loads(path.read_bytes())
        assert not set(data['seeds'])&set(SEEDS)
        assert not set(data['layouts'])&set(layouts)
    return layouts


def tests(folder):
    return {name:digest(folder/name) for name in ('crisis-protocol.json','crisis.jsonl.gz',
             'crisis.json','selection.json','arms-protocol.json','arms.jsonl.gz','arms.json','ablation.json','guarded.json','guarded.jsonl.gz',
             'guarded-protocol.json','guarded-ablation.json')}


def freeze(folder,paths):
    lock(paths[:2])
    candidate=folder/'Genesis-G13.py'
    with TemporaryDirectory() as tmp:
        entry=build(paths[2],Path(tmp)/'entry.py',guarded=use_guard(folder))
    assert json.loads((folder/('guarded-protocol.json' if use_guard(folder) else 'arms-protocol.json')).read_bytes())['candidate']==entry
    assert digest(candidate)==entry['sha256'] and entry['bytes']==candidate.stat().st_size<10_000_000
    spec=dict(candidate=entry,guarded=use_guard(folder),baselines=dict(G4=G4,G6=G6),tags=TAGS,seeds=SEEDS,layouts=fresh(),
              opponents=['G6','G4'],jobs=8,randomization=181351,criterion=BAR,tests=tests(folder))
    path=folder/'schedule.json'
    if path.exists():
        assert spec==json.loads(path.read_bytes())
    else:
        write(path,spec)
    players=parse_strategies([f'G13={candidate}',f'G4={paths[0]}',f'G6={paths[1]}'])
    return {p.name:p for p in players},spec


def keys(spec):
    return [(opp,seed,s) for opp in spec['opponents'] for seed in spec['seeds'] for s in (0,1)]


def verify_game(game,key,spec):
    opp,seed,s=key
    assert game['seed']==seed and game['layout_sha256']==spec['layouts'][SEEDS.index(seed)]
    assert game['players'][s]['sha256']==spec['candidate']['sha256']
    assert game['players'][1-s]['sha256']==spec['baselines'][opp]


def run(folder,paths):
    players,spec=freeze(folder,paths)
    profile=json.loads((folder/'memory.json').read_bytes())
    assert profile['sha256']==spec['candidate']['sha256'] and profile['steps']==299
    assert profile['load_s']<20 and profile['end']['peak_mib']<512 and profile['slow']==0
    checks=json.loads((folder/'checks.json').read_bytes())
    assert checks['sha256']==spec['candidate']['sha256']
    cache=folder/'completed'/spec['candidate']['sha256']
    cache.mkdir(parents=True,exist_ok=True)
    jobs=keys(spec)
    random.Random(spec['randomization']).shuffle(jobs)
    def leaf(k):
        return cache/('%s-%s-%s.json'%k)
    with ProcessPoolExecutor(spec['jobs'],mp_context=mp.get_context('spawn')) as pool:
        tasks={}
        for key in jobs:
            opp,seed,s=key
            if leaf(key).exists():
                verify_game(json.loads(leaf(key).read_bytes()),key,spec)
                continue
            seats=(players['G13'],players[opp])[::1-2*s]
            tasks[pool.submit(run_game,(seats,seed,300,True))]=key
        for future in as_completed(tasks):
            path=leaf(tasks[future])
            path.with_suffix('.tmp').write_text(json.dumps(future.result(),allow_nan=False))
            path.with_suffix('.tmp').replace(path)
    rows=[json.loads(leaf(key).read_bytes()) for key in keys(spec)]
    assert len(rows)==80
    packed(folder/'actions.jsonl.gz',rows)


def report(folder):
    spec=json.loads((folder/'schedule.json').read_bytes())
    assert spec['seeds']==SEEDS and spec['tags']==TAGS and spec['baselines']==dict(G4=G4,G6=G6)
    assert spec['criterion']==BAR and spec['opponents']==['G6','G4'] and spec['layouts']==fresh()
    assert spec['tests']==tests(folder) and spec['guarded']==use_guard(folder)
    assert spec['candidate']==json.loads((folder/('guarded-protocol.json' if use_guard(folder) else 'arms-protocol.json')).read_bytes())['candidate']
    assert spec['candidate']['bytes']<10_000_000
    for name in ('checks','memory'):
        assert spec['candidate']['sha256']==json.loads((folder/(name+'.json')).read_bytes())['sha256']
    logs=readlog(folder/'actions.jsonl.gz')
    assert len(logs)==80
    tasks=[]
    for key,g in zip(keys(spec),logs,strict=True):
        verify_game(g,key,spec)
        tasks.append((g,spec['candidate']['sha256'],HASH[key[0]]))
    groups={opp:[] for opp in spec['opponents']}
    with ProcessPoolExecutor(5) as pool:
        for (opp,seed,s),r in zip(keys(spec),pool.map(audit,tasks),strict=True):
            assert (seed,s)==(r['seed'],r['seat'])
            groups[opp].append(r)
    result={k:summarize(rows) for k,rows in groups.items()}
    result['passed']=all(r['summary']['stable'] for r in result.values())
    return result


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--freeze' in sys.argv:
        freeze(folder,list(map(Path,sys.argv[2:5])))
        print('Frozen 20 maps and four seat/opponent combinations per map.')
    else:
        if '--verify' not in sys.argv and '--report' not in sys.argv:
            run(folder,list(map(Path,sys.argv[2:5])))
        r=report(folder)
        if '--verify' in sys.argv:
            assert json.loads(json.dumps(r))==json.loads((folder/'results.json').read_bytes())
        else:
            write(folder/'results.json',r)
        print('Audited 80 action logs.')

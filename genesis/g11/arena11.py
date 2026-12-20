"""Single sealed batch of 80 games, no score inspection during collection."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
from tempfile import TemporaryDirectory
from common11 import *
from bundle11 import build
from arena10 import summarize
from arena import parse_strategies,run_game
from analyze import audit
import arena9

SEEDS=random.Random(1136762111).sample(range(100_000_000,2_100_000_000),20)
BAR='For EACH baseline: 40 completed 299-step games, >=27 wins, >10 wins per seat, >=15 positive pairs, positive mean margin, no G11 steps above 1s.'


def fresh():
    original=arena9.SEEDS,arena9.HERE9
    try:
        arena9.SEEDS=SEEDS
        arena9.HERE9=HERE11
        layouts=arena9.fresh(HERE11)
    finally:
        arena9.SEEDS,arena9.HERE9=original
    seen=set()
    seeds=set()
    for directory in (ARCH,TEN):
        for game in readlog(directory/'actions.jsonl.gz'):
            seen.add(game['layout_sha256'])
            seeds.add(game['seed'])
    protocol=json.loads((TEN/'protocol.json').read_bytes())
    seen.update(protocol['full_layouts'])
    seeds.update(job['seed'] for batch in protocol['train'] for job in batch)
    for item in json.loads((TEN/'manifest.json').read_bytes()):
        seen.add(item['layout'])
        seeds.add(item['seed'])
    seeds.update(r['seed'] for r in readlog(ARCH/'top.jsonl.gz'))
    assert not seen.intersection(layouts) and not seeds.intersection(SEEDS)
    return layouts


def freeze(folder,paths):
    lock(paths)
    candidate=folder/'Genesis-G11.py'
    with TemporaryDirectory() as tmp:
        entry=build(paths[1],Path(tmp)/'entry.py')
    assert digest(candidate)==entry['sha256'] and entry['bytes']==candidate.stat().st_size<10_000_000
    spec=dict(candidate=entry,baselines=dict(G4=G4,G6=G6),tags=TAGS,seeds=SEEDS,layouts=fresh(),
              opponents=['G6','G4'],jobs=8,randomization=181151,criterion=BAR,diagnosis=digest(folder/'probes.jsonl.gz'))
    path=folder/'schedule.json'
    if path.exists():
        assert spec==json.loads(path.read_bytes())
    else:
        write(path,spec)
    players=parse_strategies([f'G11={candidate}',f'G4={paths[0]}',f'G6={paths[1]}'])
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
            seats=(players['G11'],players[opp])[::1-2*s]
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
    assert spec['diagnosis']==digest(folder/'probes.jsonl.gz')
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
        freeze(folder,list(map(Path,sys.argv[2:4])))
        print('Frozen 20 maps and four seat/opponent combinations per map.')
    else:
        if '--verify' not in sys.argv and '--report' not in sys.argv:
            run(folder,list(map(Path,sys.argv[2:4])))
        r=report(folder)
        if '--verify' in sys.argv:
            assert json.loads(json.dumps(r))==json.loads((folder/'results.json').read_bytes())
        else:
            write(folder/'results.json',r)
        print('Audited 80 action logs.')

"""Freeze roster and layouts independently of all arena results."""
from shared import *
from arena import parse_strategies,run_game
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
sys.path.insert(0,str(HERE_X.parent/'g11'))
import arena11
from analyze import audit

RIVALS={
 'Seaborgium':('46519fd1fc10c79bbb3b341ea733d083','cddd0edca159afa9e23c3c0b88df1c16214683d0041782145f5c0f16c0c41592'),
 'MasterReal':('ee40d3682b14f2cf28674bec9386b448','e7250d2b4c4ce28acd202e49cc61d3337549b47f16c1fa3050d84c8d234b15a6'),
 'Deepseek':('021da77b279a24952426efa86876174e','bc982f0e4af49921b1540014c8e9ea1bb8b3020a19d61d882b7556d206667cbe')}
SEEDS=random.Random(41071206).sample(range(100_000_000,2_100_000_000),20)
BAR=('G4: all 40 full games, >=27 wins, >10 per seat, >=15 positive map sums and mean margin >0. '
     'Each public strategy: 24 full games, >12 wins, positive margin. Across public opponents: '
     'same-map paired points gain over G4 >=0 and margin gain >0. No slow step for the candidate. '
     'Qualifies only for a new-map confirmation, no auto promotion.')

def keys():
    direct=[(hero,'G4',seed,seat) for hero in ARCH for seed in SEEDS for seat in (0,1)]
    public=[(hero,opp,seed,seat) for hero in ('G4',*ARCH) for opp in RIVALS for seed in SEEDS[:12] for seat in (0,1)]
    return direct,public

def fresh(out):
    prior=arena11.SEEDS,arena11.HERE11
    try:
        arena11.SEEDS,arena11.HERE11=SEEDS,HERE_X
        layouts=arena11.fresh()
    finally:arena11.SEEDS,arena11.HERE11=prior
    for n in (11,12,13,14):
        for p in (HERE_X.parent/f'g{n}'/'evidence').glob('*schedule.json'):
            data=read(p)
            assert not set(data.get('layouts',[]))&set(layouts)
            assert not set(data.get('seeds',[]))&set(SEEDS)
    for m in (out/'manifest.json',HERE_X.parent/'g14/evidence/supplement.json'):
        raw=m.read_text()
        assert not any(str(k) in raw for k in layouts+SEEDS)
    return layouts

def plan(out,base):
    check(base)
    board=read(out/'board.json')
    panel={a['id']:a for a in board['strategies']+board['extra']}
    roster={}
    for label,(pid,sha) in RIVALS.items():
        entry=panel[pid]
        assert entry['is_public'] and digest(out/'rivals'/(label+'.py'))==sha
        seen=[a for a in read(out/'manifest.json') if pid in a['ids']]
        assert not any(a['ranks'][a['ids'].index(pid)] for a in seen)
        roster[label]=dict(sha256=sha,source='https://117.72.210.134/source/'+pid,opposing_seats=len(seen),
           **{k:entry[k] for k in ('name','board','board_rank','id','games','wins')})
    spec=dict(variants=list(ARCH),baseline=dict(sha256=G4,tag=TAG,commit=REV),public=roster,
              board=digest(out/'board.json'),training=digest(out/'training-plan.json'),
              seeds=SEEDS,layouts=fresh(out),public_maps=SEEDS[:12],gate=BAR,
              jobs=8,order=75366931,counts=list(map(len,keys())))
    locked(out/'panel.json',spec)
    return spec

def roster(out,base):
    protocol=plan(out,base)
    candidates={}
    paths={'G4':base}
    for name in ARCH:
        f=out/name
        paths[name]=f/f'Genesis-{name}.py'
        info=read(f/'delivery.json')
        prof=read(f/'memory.json')
        assert digest(paths[name])==prof['sha256']==info['sha256']
        assert paths[name].stat().st_size==info['bytes']<10_000_000
        assert prof['steps']==299 and prof['slow']==0 and prof['end']['peak_mib']<512 and prof['load_s']<20
        candidates[name]=info
    paths.update({k:out/'rivals'/(k+'.py') for k in RIVALS})
    players=parse_strategies([f'{n}={p}' for n,p in paths.items()])
    spec=dict(**protocol,candidates=candidates)
    locked(out/'schedule.json',spec)
    return {p.name:p for p in players},spec

def checked(game,key,spec):
    hero,other,seed,s=key
    entries=dict(**spec['candidates'],G4=spec['baseline'],**spec['public'])
    assert game['seed']==seed and game['layout_sha256']==spec['layouts'][SEEDS.index(seed)]
    for j,name in enumerate((hero,other)):
        p=game['players'][s^j]
        assert p['name']==name and p['sha256']==entries[name]['sha256']
    assert game['turns']==len(game['actions_and_post_cash'])

def run(out,base):
    players,spec=roster(out,base)
    cache=out/'finished'/digest(out/'schedule.json')
    cache.mkdir(parents=True,exist_ok=True)
    def target(key):return cache/('%s-%s-%d-%d.json'%key)
    rng=random.Random(spec['order'])
    with ProcessPoolExecutor(spec['jobs'],mp_context=mp.get_context('spawn')) as pool:
        # Disjoint execution stages. No summary, selection or policy change between stages.
        for work in keys():
            rng.shuffle(work)
            tasks={}
            for key in work:
                if target(key).exists():
                    checked(read(target(key)),key,spec)
                    continue
                hero,other,seed,s=key
                seats=(players[hero],players[other])[::1-2*s]
                tasks[pool.submit(run_game,(seats,seed,300,True))]=key
            for future in as_completed(tasks):
                g=future.result()
                key=tasks[future]
                checked(g,key,spec)
                tmp=target(key).with_suffix('.tmp')
                tmp.write_text(json.dumps(g,separators=(',',':'),allow_nan=False))
                tmp.replace(target(key))
    with gzip.GzipFile(filename=str(out/'actions.jsonl.gz'),mode='wb',mtime=0) as stream:
        for work in keys():
            for key in work:stream.write(target(key).read_bytes()+b'\n')
    print('All scheduled jobs closed.')

if __name__=='__main__':
    out,base=map(Path,sys.argv[1:3])
    if '--freeze' in sys.argv:print(plan(out,base)['counts'])
    else:run(out,base)

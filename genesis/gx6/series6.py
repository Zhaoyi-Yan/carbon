"""One precommitted challenge, no dev opponents or result-driven rescheduling."""
from source6 import HERE, BASE, REV, PARTS, NETS, YIG, read, save, sha, counts
from pathlib import Path
import random
import sys
import json
sys.path.insert(1, str(HERE.parent/'gx5'))
from match5 import arena, gate, TEST, FOE, K, URL, ledger

SEEDS = random.Random(62611221).sample(range(100_000_000, 2_100_000_000), 20)
MAPS = {'G6': SEEDS[:5], 'G4': SEEDS[5:10], FOE: SEEDS[10:]}
JOBS, ORDER = 5, 621122
RULE = ('X6 challenged once. Play G6 and G4 first, then Tingchao, no previews or replacements. '
        'Both seats must finish 299 moves with no forfeit. Tingchao 20/20 full, >=14 wins, '
        '>=6 per seat, >=8 positive map sums. G6 and G4 each 10/10 full, >=6 wins, '
        '>=2 per seat, >=3 positive maps. All means positive, zero slow steps by X6. No automatic promotion.')


def design():
    old = arena.arena11.SEEDS, arena.arena11.HERE11
    try:
        arena.arena11.SEEDS, arena.arena11.HERE11 = SEEDS, HERE
        layouts = arena.arena11.fresh()
    finally:
        arena.arena11.SEEDS, arena.arena11.HERE11 = old
    for sub in ('g11','g12','g13','g14','gx','gx4','gx5'):
        for f in (HERE.parent/sub/'evidence').glob('*schedule.json'):
            past = read(f)
            assert set(layouts).isdisjoint(past.get('layouts', []))
            assert set(SEEDS).isdisjoint(past.get('seeds', []))
    for f in (HERE.parent/'gx/evidence/manifest.json', HERE.parent/'g14/evidence/supplement.json'):
        raw = f.read_text()
        assert not any(str(x) in raw for x in SEEDS+layouts)
    return dict(parent=BASE, commit=REV, tags=arena.arena11.TAGS, opponents={**arena.BASES, FOE:K},
                sources={FOE:URL}, seeds=SEEDS, maps=MAPS, layouts=layouts,
                order=ORDER, jobs=JOBS, rule=RULE)


def validate_data(folder, plan):
    manifest = read(folder/'manifest.json')
    source = read(folder/'sources.json')
    assert json.loads(json.dumps(counts(manifest))) == source['partitions']
    assert source['top'][0]['id']==YIG
    assert set(r for m in manifest for r in m['ranks'] if r)==set(range(1,11))
    for k in ('layout','seed','id'):
        assert len(set((r[k],r['split']) for r in manifest)) == len(set(r[k] for r in manifest))
    assert not set(SEEDS).intersection(m['seed'] for m in manifest)
    assert not set(plan['layouts']).intersection(m['layout'] for m in manifest)
    training = read(folder/'training-plan.json')
    delivery = read(folder/'delivery.json')
    assert training['manifest']==sha(folder/'manifest.json') and training['base']==delivery['parent']==BASE
    assert training['encoding']==sha(folder/'encoding.json') and training['device']=='mps' and not training['fallback']
    assert training['script']==sha(HERE/'fit6.py')
    for name in NETS:
        unit = read(folder/(name+'-training.json'))
        assert unit['training']==sha(folder/'training-plan.json')
        assert unit['device'].startswith('mps') and not unit['fallback'] and unit['steps']>0
        assert unit['chosen']==min(unit['history'],key=lambda r:r['validation']['loss'])
        assert unit['weights']==delivery['networks'][name]==sha(folder/(name+'.npz'))
    profile, checks = read(folder/'memory.json'), read(folder/'checks.json')
    assert profile['sha256']==checks['sha256']==delivery['sha256'] and delivery['bytes']<10_000_000
    assert profile['steps']==299 and profile['load_s']<20 and profile['end']['peak_mib']<512
    assert profile['max_ms']<3000 and profile['slow'] <= 3
    assert all(x['policy_and_carbon_exact'] and x['replaced']==10 for x in checks['nets'].values())
    entries = {n:dict(sha256=h) for n,h in plan['opponents'].items()}
    return dict(**plan, entries=dict(entries, X6=delivery),
                training=sha(folder/'training-plan.json'), memory=sha(folder/'memory.json'), checks=sha(folder/'checks.json'))


def run(folder, files=None):
    plan = design()
    verify = files is None
    if verify:
        assert plan==read(folder/'design.json')
    else:
        save(folder/'design.json', plan)
    spec = validate_data(folder, plan)
    work = arena.matches(['X6'],MAPS)
    assert len(work)==40 and len({(k[2],k[3]) for k in work})==40
    arena.SEEDS, arena.JOBS, arena.ORDER = SEEDS, JOBS, ORDER
    if not verify:
        g4, g6, k = files
        arena.arena11.lock([g4,g6])
        players = arena.parse_strategies([f'X6={folder/"Genesis-X6.py"}',f'G4={g4}',f'G6={g6}',f'Tingchao={k}'])
        assert all(p.sha256 == spec['entries'][p.name]['sha256'] for p in players)
        save(folder/'schedule.json', spec)
        arena.collect(folder, spec, {p.name:p for p in players}, 'holdout', work)
    assert read(folder/'schedule.json')==spec
    held = arena.replay(folder,spec,'holdout',work)['X6']
    for g in held.values():
        g['summary'].pop('stable', None)
    flags = {opp:gate(v['summary'],opp==FOE) for opp,v in held.items()}
    record = dict(selected='X6', games=len(work), holdout=held, gates=flags, stable=all(flags.values()),
                  screen={}, combination={'tested':None}, delivery=spec['entries']['X6'])
    if verify:
        assert read(folder/'results.json')==json.loads(json.dumps(record))
        assert (folder/'games.csv').read_text()==ledger.ledger(folder)
    else:
        save(folder/'results.json', record)
        (folder/'games.csv').write_text(ledger.ledger(folder))
    print('All 40 actions logs verified.',flags)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--freeze' in sys.argv:
        save(folder/'design.json', design())
    else:
        run(folder, None if '--verify' in sys.argv else list(map(Path,sys.argv[2:5])))

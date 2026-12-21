"""Three sealed local phases, using the X4 paired arena and independent cash replay."""
from pack5 import HERE, BASE, PARENT, MODS, path, pack, digest
import tournament as arena
from bundle4 import K, URL
import ledger
from itertools import combinations
from pathlib import Path
import sys
import json
import random
import subprocess
from statistics import mean

FOE = arena.FOE
TEST = arena.TEST
START = 'X4E'
POOL = [START, *MODS]
ALL = [''.join(c) for n in range(1, 5) for c in combinations(MODS, n)]
SEEDS = random.Random(501225483).sample(range(100_000_000, 2_100_000_000), 20)
DEV = {FOE: SEEDS[:3], 'G6': SEEDS[3:4], 'G4': SEEDS[4:5]}
FINAL = {FOE: SEEDS[10:], 'G6': SEEDS[5:10], 'G4': SEEDS[5:10]}
JOBS, ORDER = 5, 831625
RULE = [
    'First G6 and G4, then Tingchao. Full paired 299-step games only. No substitutions, retain every failure.',
    'Compare each module to X4E by the intersection of completed seed/seat pairs per opponent.',
    'Screen: no own fault, >=2 common Tingchao maps, >=2 improved clipped map sums and nonnegative points gain there. Both regression pairs required, combined regression points gain >=-1. Cap each margin at +/-1500.',
    'Combine only passing modules if >=2. Use the exact same screen and criteria for the combination.',
    'Choose among passers. If none pass, test the highest ranked singleton for diagnosis only. Prefer fault-free, then points vs Tingchao plus 0.25*regression points, then clipped margin vs Tingchao and name.',
    'Holdout: Tingchao 20/20 full, >=14 wins, >=6 wins each seat, >=8 positive maps, mean>0. Regression each 10/10 full, >=6 wins, >=2 per seat, >=3 positive maps, mean>0. No slow candidate steps. No automatic submissions.'
]


def schedule(entries):
    before = arena.arena11.SEEDS, arena.arena11.HERE11
    try:
        arena.arena11.SEEDS, arena.arena11.HERE11 = SEEDS, HERE
        layouts = arena.arena11.fresh()
    finally:
        arena.arena11.SEEDS, arena.arena11.HERE11 = before
    for sub in ('g11','g12','g13','g14','gx','gx4'):
        for f in (HERE.parent/sub/'evidence').glob('*schedule.json'):
            old = arena.read(f)
            assert set(layouts).isdisjoint(old.get('layouts', []))
            assert set(SEEDS).isdisjoint(old.get('seeds', []))
    for f in (HERE.parent/'gx/evidence/manifest.json', HERE.parent/'g14/evidence/supplement.json'):
        text = f.read_text()
        assert not any(str(s) in text for s in SEEDS+layouts)
    assert set(entries) == set(ALL+POOL+list(TEST))
    assert entries[FOE]['sha256'] == K and entries[START]['sha256'] == BASE
    for n, v in arena.BASES.items():
        assert entries[n]['sha256'] == v
    for n in ALL:
        assert entries[n]['parent'] == BASE and entries[n]['modules'] == n
    assert all(p['bytes'] < 10_000_000 for p in entries.values())
    inputs = {f: digest(HERE/'evidence'/f) for f in ('learning.json', 'prototypes.json')}
    return dict(entries=entries, tags=arena.arena11.TAGS, parent_commit=PARENT, public=URL,
                seeds=SEEDS, layouts=layouts, jobs=JOBS, order=ORDER, development=DEV, confirmation=FINAL,
                decision=RULE, targets=inputs)


def freeze(out, base, k, g4, g6):
    arena.arena11.lock([g4, g6])
    files = {START: base, FOE: k, 'G4': g4, 'G6': g6}
    entries = {n: dict(bytes=f.stat().st_size, sha256=digest(f)) for n, f in files.items()}
    for name in ALL:
        files[name] = path(out, name)
        entries[name] = pack(base, name, files[name])
    spec = schedule(entries)
    arena.locked(out/'schedule.json', spec)
    players = arena.parse_strategies([f'{n}={f}' for n,f in files.items()])
    assert all(p.sha256 == entries[p.name]['sha256'] for p in players)
    return spec, {p.name:p for p in players}


def own_errors(table):
    return sum(bool(r['players'][r['seat']].get('failure')) for g in table.values() for r in g['rows'])


def comparison(table, base):
    report = {}
    for opponent in TEST:
        a, b = table[opponent], base[opponent]
        def pairs(g):
            return {(r['seed'], r['seat']): r for r in g['rows'] if r['counted']}
        cur, ref = pairs(a), pairs(b)
        keys = sorted(cur.keys() & ref.keys())
        def cap(r):
            return max(-1500., min(1500., r['margin']))
        def points(r):
            return r['win']+.5*r['draw']
        diffs = [sum(cap(cur[seed, i])-cap(ref[seed, i]) for i in (0, 1)) for seed, seat in keys if seat == 0]
        report[opponent] = dict(common_maps=len(diffs), up=sum(v > 0 for v in diffs),
            points_gain=sum(points(cur[k])-points(ref[k]) for k in keys),
            capped_sum_gains=[round(v, 2) for v in diffs], deltas=arena.differences(table, base, opponent))
    k = report[FOE]
    accepted = (not own_errors(table) and k['common_maps'] >= 2 and k['up'] >= 2 and k['points_gain'] >= 0
                and all(report[n]['common_maps'] == 1 for n in TEST[:2])
                and sum(report[n]['points_gain'] for n in TEST[:2]) >= -1)
    return dict(opponents=report, qualifies=accepted, faults=own_errors(table))


def choose(screen, comparisons):
    good = [n for n in comparisons if comparisons[n]['qualifies']]
    rank = {n: [not own_errors(screen[n]), arena.points(screen[n][FOE])+.25*arena.regression(screen[n]),
                arena.clipped(screen[n][FOE])] for n in comparisons}
    winner = max(good or list(MODS), key=lambda n: (*rank[n], n))
    return dict(chosen=winner, eligible=good, diagnostic=not good, ranks=rank)


def gate(s, main):
    p = s['paired']
    return (p['n'] == (20 if main else 10) and p['wins'] >= (14 if main else 6)
            and min(t['wins'] for t in s['seats']) >= (6 if main else 2)
            and s['positive_maps'] >= (8 if main else 3) and p['mean'] > 0 and not s['times'][0]['slow'])


def execute(out, spec, players=None, fixture=None):
    verify = players is None
    # The original collector reads these globals when validating, scheduling
    # and replaying the fixed set of map IDs. No change to game adjudication.
    arena.SEEDS, arena.JOBS, arena.ORDER = SEEDS, JOBS, ORDER
    def save(name, value):
        f = out/name
        if verify:
            assert arena.read(f) == json.loads(json.dumps(value)), f
        else:
            arena.locked(f, value)
    def profiles(names):
        for n in names:
            f = out/('memory-'+n+'.json')
            if not verify and not f.exists():
                subprocess.run([sys.executable, HERE/'measure5.py', out, players[START].path, fixture, n], check=True)
            data = arena.read(f)
            assert data['sha256'] == spec['entries'][n]['sha256'] and data['steps'] == 299
            assert data['slow'] == 0 and data['load_s'] < 20 and data['end']['peak_mib'] < 512
            assert data['x5']['nonconstant'] > 0
    def stage(phase, names, seeds):
        keys = arena.matches(names, seeds)
        if not verify:
            arena.collect(out, spec, players, phase, keys)
        table = arena.replay(out, spec, phase, keys)
        for line in table.values():
            for group in line.values():
                group['summary'].pop('stable', None)
        return table
    profiles([*MODS, ''.join(MODS)])
    screen = stage('screen', POOL, DEV)
    comparisons = {n: comparison(screen[n], screen[START]) for n in MODS}
    keep = ''.join(n for n in MODS if comparisons[n]['qualifies'])
    combo = dict(passed=keep, tested=keep if len(keep) >= 2 else None)
    save('combination.json', combo)
    if combo['tested']:
        profiles([keep])
        screen.update(stage('combination', [keep], DEV))
        comparisons[keep] = comparison(screen[keep], screen[START])
    selection = choose(screen, comparisons)
    save('selection.json', selection)
    name = selection['chosen']
    held = stage('holdout', [name], FINAL)[name]
    gates = {k: gate(g['summary'], k == FOE) for k,g in held.items()}
    record = dict(screen=screen, combination=combo, comparisons=comparisons, selected=name,
                  holdout=held, gates=gates, stable=all(gates.values()) and not selection['diagnostic'],
                  delivery=spec['entries'][name], games=50+10*int(bool(combo['tested']))+40)
    save('results.json', record)
    table = ledger.ledger(out)
    assert len(table.splitlines()) == record['games']+1
    if verify:
        assert table == (out/'games.csv').read_text()
    else:
        (out/'games.csv').write_text(table)
        (out/'Genesis-X5.py').write_bytes(players[name].path.read_bytes())
        assert digest(out/'Genesis-X5.py') == record['delivery']['sha256']
    print('Batch closed.', record['games'], name, record['stable'])


if __name__ == '__main__':
    out = Path(sys.argv[1])
    if '--verify' in sys.argv:
        spec = arena.read(out/'schedule.json')
        assert spec == schedule(spec['entries'])
        execute(out, spec)
    else:
        spec, players = freeze(out, *map(Path, sys.argv[2:6]))
        if '--freeze' not in sys.argv:
            execute(out, spec, players, Path(sys.argv[6]))

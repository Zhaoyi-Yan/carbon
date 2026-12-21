"""Run complete, disjoint phases locally. Selection reads only closed batches."""
from prepare4 import LABELS, candidate
from bundle4 import HERE, X2, K, URL, build
from pathlib import Path
import sys
sys.path.insert(1, str(HERE.parent/'gx'))
from panel import arena11, parse_strategies, run_game, audit, digest, read, write, locked
from report import delta
import gzip
import json
import multiprocessing as mp
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from statistics import mean

FOE = 'Tingchao'
TEST = ('G6', 'G4', FOE)
BASES = {k: arena11.HASH[k] for k in TEST[:2]}
SHA = dict(**BASES, X2=X2, Tingchao=K)
PRE = ('X2', 'A', 'B', 'C', 'E')
SEEDS = random.Random(490774213).sample(range(100_000_000, 2_100_000_000), 40)
DEV = {FOE: SEEDS[:6], 'G6': SEEDS[6:8], 'G4': SEEDS[6:8]}
FINAL = {FOE: SEEDS[20:], 'G6': SEEDS[8:18], 'G4': SEEDS[8:18]}
RULE = [
    'Run X2, A, B, C, E and a public-base control on G6/G4, then the five against Tingchao.',
    'Only full 299-step paired games. A/B/C must match or beat X2 points vs Tingchao, improve clipped mean (+/-1500), improve >=4/6 map sums and lose <=1 point vs X2 across regressions. No incomplete screens for inclusion.',
    'D combines all qualifying changes. If fewer than two qualify, test ABC as an interaction check only. A singleton keeps its original file.',
    'Choose one of A, B, C, E or qualified D on screening data. Prefer complete panels, then Tingchao points plus 0.25 times G6+G4 points, then clipped margin and name. Never select the diagnostic union.',
    'New maps. 40 vs Tingchao: >=27 wins, >=11 per seat, >=15 positive sums, mean >0. Each regression: 20/20 full, >=11 wins, >=5 per seat, positive mean. No slow candidate moves on confirmation. No automatic promotion.'
]
JOBS = 7
ORDER = 612765

def layouts():
    old = arena11.SEEDS, arena11.HERE11
    result = []
    try:
        for i in (0, 20):
            arena11.SEEDS, arena11.HERE11 = SEEDS[i:i+20], HERE
            result += arena11.fresh()
    finally:
        arena11.SEEDS, arena11.HERE11 = old
    assert len(set(result)) == len(SEEDS)
    refs = [HERE.parent/'g14/evidence/supplement.json', HERE.parent/'gx/evidence/manifest.json']
    for name in ('g11', 'g12', 'g13', 'g14', 'gx'):
        refs += list((HERE.parent/name/'evidence').glob('*schedule.json'))
    for f in refs:
        raw = f.read_text()
        assert not any(str(s) in raw for s in SEEDS + result), f
    assert set(SEEDS).isdisjoint({376279398})
    return result


def protocol(entries):
    assert set(entries) == set(SHA) | set(LABELS)
    assert all(entries[k]['sha256'] == v for k, v in SHA.items())
    for name, row in entries.items():
        assert row['bytes'] < 10_000_000
        if name in LABELS:
            assert row['variant'] == name
            assert row['base'] == (FOE if name == 'E' else 'X2')
    return dict(entries=entries, tags=arena11.TAGS, kunlun=URL, author='KunlunCarbon2026',
                x2_commit='296b3552d4bbe2b8fb802caa6165b660a0c361b0', seeds=SEEDS, layouts=layouts(),
                screen=DEV, holdout=FINAL, jobs=JOBS, order=ORDER, decision=RULE)


def freeze(out, x2, kunlun, g4, g6):
    arena11.lock([g4, g6])
    files = dict(X2=x2, Tingchao=kunlun, G4=g4, G6=g6)
    entries = {k: dict(sha256=digest(v), bytes=v.stat().st_size) for k, v in files.items()}
    for n in LABELS:
        files[n] = candidate(out, n)
        entries[n] = build(kunlun if n == 'E' else x2, n, files[n])
    spec = protocol(entries)
    locked(out/'schedule.json', spec)
    roster = parse_strategies([f'{n}={f}' for n, f in files.items()])
    assert all(p.sha256 == entries[p.name]['sha256'] for p in roster)
    return spec, {p.name: p for p in roster}


def profiles(folder, spec):
    data = {}
    for name in (*LABELS, FOE):
        p = read(folder/('memory-'+name+'.json'))
        assert p['sha256'] == spec['entries'][name]['sha256']
        assert p['steps'] == 299 and p['slow'] == 0 and p['load_s'] < 20 and p['end']['peak_mib'] < 512
        data[name] = p
    assert len({p['fixture_sha256'] for p in data.values()}) == 1
    assert data['E']['cached'] > 0
    return data


def matches(names, field):
    return [(n, opp, seed, s) for opp in TEST for n in names if n != opp
            for seed in field[opp] for s in (0, 1)]


def validate(g, key, spec):
    name, opp, seed, seat = key
    assert g['seed'] == seed and g['layout_sha256'] == spec['layouts'][SEEDS.index(seed)]
    assert g['episode_steps'] == 300 and g['turns'] == len(g['actions_and_post_cash'])
    for i, n in enumerate((name, opp)):
        p = g['players'][i ^ seat]
        assert p['sha256'] == spec['entries'][n]['sha256'] and p['name'] == n


def collect(out, spec, players, phase, keys):
    cache = out/'finished'/digest(out/'schedule.json')/phase
    cache.mkdir(parents=True, exist_ok=True)
    def path(k):
        return cache/('%s-%s-%s-%s.json' % k)
    rng = random.Random(ORDER)
    with ProcessPoolExecutor(JOBS, mp_context=mp.get_context('spawn')) as pool:
        for side in [False, True]:
            # Finish both deployed regression opponents before the public matches.
            work = [k for k in keys if (k[1] == FOE) == side]
            rng.shuffle(work)
            tasks = {}
            for k in work:
                if path(k).exists():
                    validate(read(path(k)), k, spec)
                    continue
                n, opp, seed, s = k
                seats = (players[n], players[opp])[::1-2*s]
                tasks[pool.submit(run_game, (seats, seed, 300, True))] = k
            for fut in as_completed(tasks):
                k = tasks[fut]
                g = fut.result()
                validate(g, k, spec)
                temp = path(k).with_suffix('.tmp')
                temp.write_text(json.dumps(g, allow_nan=False, separators=(',', ':')))
                temp.replace(path(k))
    target = out/(phase+'.jsonl.gz')
    tmp = target.with_suffix('.tmp')
    with gzip.GzipFile(filename=str(tmp), mode='wb', mtime=0) as stream:
        for k in keys:
            stream.write(path(k).read_bytes()+b'\n')
    tmp.replace(target)


def replay(out, spec, phase, keys):
    with gzip.open(out/(phase+'.jsonl.gz')) as stream:
        games = [json.loads(line) for line in stream]
    assert len(games) == len(keys)
    items = []
    for k, g in zip(keys, games, strict=True):
        validate(g, k, spec)
        items.append((g, spec['entries'][k[0]]['sha256'], spec['entries'][k[1]]['sha256']))
    table = {}
    with ProcessPoolExecutor(5, mp_context=mp.get_context('spawn')) as pool:
        for k, r in zip(keys, pool.map(audit, items), strict=True):
            assert (r['seed'], r['seat']) == k[2:]
            table.setdefault(k[0], {}).setdefault(k[1], []).append(r)
    for groups in table.values():
        for opp, rows in groups.items():
            group = arena11.summarize(rows)
            if phase != 'holdout' or opp != FOE:
                group['summary'].pop('stable')
            groups[opp] = group
    return table


def points(group):
    p = group['summary']['paired']
    return p['wins'] + .5*p['draws']


def clipped(group):
    return mean([max(-1500, min(1500, r['margin'])) for r in group['rows'] if r['counted']] or [-1500])


def complete(group):
    return all(len(g['rows']) == g['summary']['paired']['n'] for g in group.values())


def regression(group):
    return sum(points(group[n]) for n in TEST[:2])


def combine(panel):
    base = panel['X2']
    info = {}
    for name in 'ABC':
        row = panel[name]
        # Pair by map identity even if different maps have an early finish.
        # Incomplete screens remain ineligible regardless of these diagnostics.
        reference = {s: a+b for s, a, b in base[FOE]['pairs']}
        up = sum(a+b > reference[s] for s, a, b in row[FOE]['pairs'] if s in reference)
        dp = points(row[FOE])-points(base[FOE])
        dm = clipped(row[FOE])-clipped(base[FOE])
        dr = regression(row)-regression(base)
        ok = complete(base) and complete(row) and dp >= 0 and dm > 0 and up >= 4 and dr >= -1
        info[name] = dict(points_gain=dp, clipped_gain=round(dm, 3), maps_up=up,
                          regression_gain=dr, comparable=complete(base) and complete(row), qualifies=ok)
    chosen = ''.join(k for k in info if info[k]['qualifies'])
    return dict(modules=info, passed=chosen, tested=chosen if len(chosen) >= 2 else 'ABC', diagnostic=len(chosen) < 2)


def score(row):
    return (complete(row), points(row[FOE]) + .25*regression(row), clipped(row[FOE]))


def winner(panel, rule):
    eligible = list(PRE[1:])
    if not rule['diagnostic']:
        eligible.append(rule['tested'])
    return max(eligible, key=lambda n: (*score(panel[n]), n))


def differences(row, control, opp):
    def pairs(data):
        return {(opp, r['seed'], r['seat']): r for r in data[opp]['rows']}
    return delta(pairs(row), pairs(control))


def passed(groups):
    def ok(g):
        s = g['summary']
        p = s['paired']
        return p['n'] == 20 and p['wins'] >= 11 and min(t['wins'] for t in s['seats']) >= 5 and p['mean'] > 0 and s['times'][0]['slow'] == 0
    return groups[FOE]['summary']['stable'] and all(ok(groups[n]) for n in TEST[:2])


def execute(out, spec, players=None, recount=False):
    profiles(out, spec)
    def stage(name, jobs):
        if players is not None:
            collect(out, spec, players, name, jobs)
        return replay(out, spec, name, jobs)
    screen = stage('screen', matches((*PRE, FOE), DEV))
    rule = combine(screen)
    if (out/'initial-counts.json').exists():
        original = read(out/'initial-counts.json')
        assert all(original[k] == rule[k] for k in ('passed', 'tested', 'diagnostic'))
        for n in 'ABC':
            for key, value in original['modules'][n].items():
                if key != 'maps_up':
                    assert value == rule['modules'][n][key]
    def save(name, obj):
        path = out/name
        if players is None and not recount:
            assert read(path) == json.loads(json.dumps(obj))
        else:
            locked(path, obj)
    save('combination.json', rule)
    screen.update(stage('combination', matches([rule['tested']], DEV)))
    best = winner(screen, rule)
    save('selection.json', dict(candidate=best, rankings={n: score(screen[n]) for n in (*PRE[1:], rule['tested'])}))
    held = stage('holdout', matches([best], FINAL))
    stable = passed(held[best])
    changes = {n: {opp: differences(screen[n], screen['X2'], opp) for opp in TEST}
               for n in (*PRE[1:], rule['tested'])}
    changes['E-vs-public-base'] = {opp: differences(screen['E'], screen[FOE], opp) for opp in TEST[:2]}
    record = dict(screen=screen, combination=rule, changes=changes, selected=best,
                  holdout=held[best], stable=stable, sha256=spec['entries'][best]['sha256'])
    save('results.json', record)
    print('Batch closed.', best, 'passes all gates:', stable)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    if '--verify' in sys.argv or '--recount' in sys.argv:
        spec = read(out/'schedule.json')
        assert spec == protocol(spec['entries'])
        execute(out, spec, recount='--recount' in sys.argv)
    else:
        spec, players = freeze(out, *map(Path, sys.argv[2:6]))
        if '--freeze' not in sys.argv:
            execute(out, spec, players)

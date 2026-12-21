"""Reconstruct the longest stretch without either trees or a planter. No agent inference."""
import json
import gzip
import sys
from pathlib import Path
from itertools import groupby
from statistics import median, mean
from leader import YIG, observe
from tournament import HERE, FOE, arena11, read, locked
from zerosum_env.envs.carbon import carbon


def streak(items):
    return max((list(g) for ok, g in groupby(items, lambda r: not (r['trees'] or r['planters'])) if ok),
               key=len, default=[])


def local(g, name):
    seat = [p['name'] for p in g['players']].index(name)
    st, env = arena11.benchmark.new_game(g['seed'], 300)
    values = []
    for t, (actions, cash) in enumerate(g['actions_and_post_cash'], 1):
        for p, cmd in enumerate(actions):
            st[p].action = cmd
        carbon.compute_next_board(st, env)
        obs = st[0].observation
        assert [p[0] for p in obs.players] == cash
        cash, bases, workers, trees = obs.players[seat]
        planters = sum(k == 'PLANTER' for _, _, k in workers.values())
        values.append(dict(t=t, cash=cash, trees=len(trees), planters=planters,
                           cargo=round(sum(c for _, c, _ in workers.values()), 2),
                           count=len(workers)))
    run = streak(values)
    return dict(seed=g['seed'], seat=seat, status=g['status'], length=len(run),
                start=run[0]['t'] if run else None, end=run[-1]['t'] if run else None,
                won=g['winner'] == seat, below30=sum(r['cash'] < 30 for r in run),
                liquid_and_under_cap=sum(r['cash'] >= 30 and r['count'] < 10 for r in run),
                samples=[v for v in values if v['t'] in (30, 50, 70, 100, 150, 200, 250, 299)])


def public():
    p = HERE/'leader'
    newer = json.loads(gzip.decompress((p/'followup.json.gz').read_bytes()))
    y, games = newer['leader'], newer['matches']
    assert y['id'] == YIG and len(games) == len({(g['id'],g['game']) for g in games}) == y['games'] == 49
    assert all(g['state'] == 'done' and y['name'] in (g['name_a'],g['name_b']) for g in games)
    losses = [g for g in games if g['name_'+g['winner']] != y['name']]
    assert len(losses) == 1 and y['wins'] == 48
    d = newer['defeat']
    assert d['metadata']['id'] == losses[0]['id']
    row = observe(d, read(p/'ranks.json')['ranks'])
    assert row['seat'] == 1 and row['turns'] == 299 and not row['win']
    deaths = [e[0] for e in d['events'] if e[2] == 1 and e[1] == 'death' and e[3] == 'planter']
    assert max(deaths) == 43
    assert not any(e[1] == 'recruit' and e[3] == 'planter' and e[2] == 1 and e[0] > 43 for e in d['events'])
    assert all(not any(b[2:4]) for t, a, b, _ in d['samples'] if t >= 60)
    assert not any(e[1] in ('plant', 'seize') and e[2] == 1 and e[0] > 55 for e in d['events'])
    return dict(url=row['url'], score=row['cash']['299'], first100=row['stages']['0-100'],
                last_planter=max(deaths), last_steals=[e[0] for e in d['events'] if e[1] == 'seize' and e[2] == 0 and 43 < e[0] <= 55],
                total=row['stages']['0-299'])


def analyze(folder):
    d = read(folder/'results.json')
    group = d['holdout'][FOE]
    logs = [json.loads(line) for line in gzip.open(folder/'holdout.jsonl.gz')]
    rows = [local(g, d['selected']) for g in logs if FOE in [p['name'] for p in g['players']]]
    assert len(rows) == 40
    for a, b in zip(rows, group['rows'], strict=True):
        assert (a['seed'], a['seat']) == (b['seed'], b['seat'])
        a.update(counted=b['counted'], margin=b['margin'])
    main = [r for r in rows if r['counted']]
    worst = min(main, key=lambda r: r['margin'])
    other = [r['margin'] for r in main if r['seed'] != worst['seed']]
    return dict(official=public(), worst=worst, full_pair_median=median(r['margin'] for r in main),
                sensitivity_without_worst_map=round(mean(other), 3), rows=rows)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    report = analyze(folder)
    locked(folder/'diagnostic.json', report)
    print(report['official'])
    print(report['worst'])
    print([(r['seed'], r['seat'], r['length'], r['margin']) for r in report['rows'] if r['length'] >= 50])

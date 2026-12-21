"""After the complete tournament, reconstruct role counts and the two liquidity ledgers."""
from match5 import HERE, START, TEST, FOE, arena
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from statistics import mean
import sys
from zerosum_env.envs.carbon import carbon
from analyze import STEP, MOVES


def one(item):
    g, seat = item
    state, env = arena.arena11.benchmark.new_game(g['seed'], 300)
    totals = [Counter(), Counter()]
    results = []
    drought = [0, 0]
    for t, (acts, cash) in enumerate(g['actions_and_post_cash'], 1):
        before = state[0].observation.players
        homes = {p:i for i, team in enumerate(before) for p in team[1].values()}
        for i, team in enumerate(before):
            state[i].action = acts[i]
            for uid, (q, load, role) in team[2].items():
                if role != 'COLLECTOR' or load <= 0:
                    continue
                cell = int(STEP[q, MOVES.index(acts[i].get(uid, ''))])
                if cell in homes:
                    totals[homes[cell]]['bank'] += load
                    totals[homes[cell]]['arrivals'] += 1
        carbon.compute_next_board(state, env)
        players = state[0].observation.players
        assert [p[0] for p in players] == cash
        for i, (money, _, workers, trees) in enumerate(players):
            v = totals[i]
            carts = [w for w in workers.values() if w[2] == 'COLLECTOR']
            no_planter = len(carts) == len(workers)
            empty = not trees and no_planter
            dry = empty and money < 30
            aboard = sum(w[1] for w in carts)
            drought[i] = drought[i]+1 if dry else 0
            v['longest_dry'] = max(v['longest_dry'], drought[i])
            v['dry'] += int(dry)
            v['without_grove_or_planter'] += int(empty)
            v['locked_cargo'] += int(money < 30 and aboard >= 150)
            v['tree_turns'] += len(trees)
            v['dead_heavy'] += sum(uid not in workers and w[1] >= 100 and w[2] == 'COLLECTOR'
                                   for uid,w in before[i][2].items())
            if t in (40, 50, 100, 250, 299):
                v[f'trees{t}'] = len(trees)
                v[f'planters{t}'] = len(workers)-len(carts)
                v[f'collectors{t}'] = len(carts)
                v[f'cash{t}'] = money
                v[f'cargo{t}'] = aboard
                v[f'bank{t}'] = v['bank']
                v[f'arrivals{t}'] = v['arrivals']
        if t == 299:
            for i in (seat, 1-seat):
                v = totals[i]
                v['bank'] += 0
                v['arrivals'] += 0
                v['cash'] = cash[i]
                results.append({k:round(v[k], 5) for k in v})
    return results


def report(out):
    d = arena.read(out/'results.json')
    jobs, labels = [], []
    for phase in ('screen', 'combination', 'holdout'):
        if phase == 'combination' and not d['combination']['tested']:
            continue
        for line in gzip.open(out/(phase+'.jsonl.gz')):
            g = json.loads(line)
            names = [p['name'] for p in g['players']]
            side = int(names[0] in TEST)
            hero, foe = names[side], names[1-side]
            group = d['holdout'][foe] if phase == 'holdout' else d['screen'][hero][foe]
            r, = [r for r in group['rows'] if (r['seed'],r['seat']) == (g['seed'], side)]
            if r['counted']:
                jobs.append((g, side))
                labels.append(('confirmation' if phase == 'holdout' else hero, foe, r))
    groups = {}
    with ProcessPoolExecutor(5) as pool:
        for (hero, foe, r), (us, them) in zip(labels, pool.map(one, jobs), strict=True):
            for key, t in (('bank100', '100'), ('bank', '299')):
                assert abs(us[key]-them[key]-r['checkpoints'][t]['bank']) < .001
            pair = groups.setdefault(hero, {}).setdefault(foe, {})
            pair[str(r['seed'])+'-'+str(r['seat'])] = dict(own=us, other=them,
                tree_net100=r['checkpoints']['100']['trees_net'],
                margin100=r['checkpoints']['100']['margin'], margin=r['margin'])
    outdata = {}
    for hero, foes in groups.items():
        stats = outdata.setdefault(hero, {})
        for foe, panel in foes.items():
            def averages(data):
                rows = list(data)
                if not rows:
                    return {}
                info = {k:round(mean(x[k] for x in rows), 3) for k in ('tree_net100','margin100','margin')}
                for group in ('own', 'other'):
                    info[group] = {k:round(mean(x[group][k] for x in rows), 3) for k in rows[0][group]}
                return info
            summary = dict(n=len(panel), absolute=averages(panel.values()))
            if hero not in (START, 'confirmation'):
                base = groups.get(START, {}).get(foe, {})
                common = sorted(panel.keys() & base.keys())
                summary.update(common=len(common), matched=averages(panel[k] for k in common),
                               control=averages(base[k] for k in common))
            stats[foe] = summary
    # Cash-in plus change in outstanding stock measures inventory turnover.
    # It is neither spendable cash nor an estimate of safe future delivery.
    phases = {}
    for foe, games in groups['confirmation'].items():
        periods = phases[foe] = {}
        for left, right in ((0, 100), (100, 250), (250, 299), (0, 299)):
            accounts = {}
            for team in ('own', 'other'):
                def change(k):
                    return mean(row[team][k+str(right)]-row[team].get(k+str(left), 0.)
                                for row in games.values())
                events = change('arrivals')
                bank, inventory = change('bank'), change('cargo')
                accounts[team] = dict(arrivals=round(events, 3), bank=round(bank, 3),
                    per_arrival=round(bank/events, 3) if events else None,
                    inventory_change=round(inventory, 3), combined=round(bank+inventory, 3))
            periods[f'{left}-{right}'] = accounts
    return dict(selected=d['selected'], stats=outdata, confirmation_periods=phases, rows=groups)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    result = report(folder)
    if '--verify' in sys.argv:
        assert arena.read(folder/'effects.json') == result
    else:
        arena.locked(folder/'effects.json', result)
    print('Reconstructed both seats for', sum(len(p) for groups in result['rows'].values() for p in groups.values()), 'games.')

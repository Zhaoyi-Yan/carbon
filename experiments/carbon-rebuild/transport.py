"""Compare contested and uncontested transport from real and local trajectories."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import benchmark
benchmark.configure_engine()
from zerosum_env.envs.carbon import carbon


def distance(p, q):
    dx = abs(p % 15 - q % 15)
    dy = abs(p // 15 - q // 15)
    return min(dx, 15-dx) + min(dy, 15-dy)


def record(counters, before, after, seat):
    stats = counters[seat]
    _, bases, own, _ = before[seat]
    rival = before[1-seat][2]
    now = after[seat][2]
    stats['steps'] += 1
    stats['trees'] += len(before[seat][3])
    for wid, (p, load, kind) in own.items():
        if kind != 'COLLECTOR':
            continue
        stats['collector_steps'] += 1
        if wid not in now:
            stats['dead_load'] += load
        if load == 0:
            stats['empty_steps'] += 1
            if any(k == 'COLLECTOR' and c >= 100 and distance(p, q) <= 2 for q,c,k in rival.values()):
                stats['empty_near_heavy'] += 1
        if load < 100:
            continue
        stats['heavy_steps'] += 1
        danger = [q for q,c,k in rival.values() if k == 'COLLECTOR' and c <= load and distance(p, q) <= 2]
        stats['contested'] += bool(danger)
        if wid not in now:
            stats['lost_heavy'] += 1
        else:
            dst = now[wid][0]
            stats['arrivals'] += dst in bases.values()
            stats['delivered'] += load * (dst in bases.values())
            stats['risky_survivals'] += any(distance(dst, q) <= 1 for q in danger)


def archive(root, groups):
    ranks = {r['id']: r['board_rank'] for r in json.loads((HERE/'board.json').read_text())}
    for g in json.loads((root/'index.json').read_text()):
        if g['steps'] != 299 or set(g['statuses'].values()) != {'DONE'}:
            continue
        ids = [g['strategies'][s]['id'] for s in g['order']]
        ranks_here = [ranks.get(i, 1000) for i in ids]
        if min(ranks_here) > 20:
            continue
        frames = json.loads(gzip.decompress((root/g['file']).read_bytes()))['steps']
        counters = [Counter(), Counter()]
        for seat, rank in enumerate(ranks_here):
            if rank > 20:
                continue
            key = 'top1-3' if rank <= 3 else 'top4-20'
            for t in range(299):
                record(counters, frames[t][0]['observation']['players'],
                       frames[t+1][0]['observation']['players'], seat)
            groups[key].append(counters[seat])
            if rank <= 3:
                groups['rank'+str(rank)].append(counters[seat])


def local(path, groups):
    for line in gzip.decompress(path.read_bytes()).splitlines():
        g = json.loads(line)
        if g['status'] != 'completed' or g['turns'] != 299:
            continue
        counters = [Counter(), Counter()]
        state, env = benchmark.new_game(g['seed'], 300)
        for moves, expected in g['actions_and_post_cash']:
            prev = state[0].observation.players
            for i in (0, 1):
                state[i].action = moves[i]
            carbon.compute_next_board(state, env)
            post = state[0].observation.players
            assert [p[0] for p in post] == expected
            for i in (0, 1):
                record(counters, prev, post, i)
        for seat, p in enumerate(g['players']):
            groups[path.name.split('.')[0]+'/'+p['name']].append(counters[seat])


def summary(games):
    total = sum(games, Counter())
    def rate(a, b):
        return round(total[a] / max(1, total[b]), 4)
    return dict(seats=len(games), dead_cargo=round(total['dead_load']/len(games),1),
                mean_trees=rate('trees','steps'), heavy_per_step=rate('heavy_steps','steps'),
                contested_share=rate('contested','heavy_steps'),
                lost_per_1000_heavy_steps=round(1000*total['lost_heavy']/max(1,total['heavy_steps']), 2),
                mean_arrival_load=rate('delivered','arrivals'),
                empty_near_heavy_share=rate('empty_near_heavy','empty_steps'),
                heavy_arrivals_per_seat=round(total['arrivals']/len(games), 1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('batches', type=Path, nargs='*')
    args = p.parse_args()
    groups = defaultdict(list)
    archive(args.snapshot, groups)
    for path in args.batches:
        local(path,groups)
    output = {key:summary(games) for key, games in groups.items()}
    (HERE/'transport.json').write_text(json.dumps(output,indent=2)+'\n')
    print(output)

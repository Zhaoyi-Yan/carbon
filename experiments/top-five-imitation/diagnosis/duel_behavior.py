"""Compare realized revenues and repeated collector movements on exactly the same games."""
import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[2]
sys.path.insert(0, str(root))
sys.path.insert(0, str(here.parent))
from policy import LAND, ACTIONS
from benchmark import configure_engine, new_game

configure_engine()
from zerosum_env.envs.carbon import carbon


def run(record, sha):
    rank = [p['sha256'] for p in record['players']].index(sha)
    state, env = new_game(record['seed'], 300)
    assert env.configuration.moveCost == env.configuration.smeltCost == 0
    by_phase = collections.defaultdict(lambda: [collections.Counter(), collections.Counter()])
    visited = [{}, {}]
    for t, (actions, cash) in enumerate(record['actions_and_post_cash'], 1):
        before = state[0].observation.players
        groups = collections.defaultdict(list)
        for side, pl in enumerate(before):
            for key, (pos, loaded, role) in pl[2].items():
                move = ACTIONS.index(actions[side].get(key, 'NONE'))
                groups[int(LAND[pos, move])].append((side, key, loaded, role))
        for s, act in zip(state, actions):
            s.action = act
        carbon.compute_next_board(state, env)
        after = state[0].observation.players
        assert all(abs(after[i][0] - cash[i]) < .005 for i in (0, 1))
        phase = 'first50' if t <= 50 else ('51to150' if t <= 150 else 'after150')
        for side in (0, 1):
            c = by_phase[phase][side]
            pl = after[side]
            old = before[side]
            c['turns'] += 1
            c['cash_turns'] += pl[0]
            c['tree_turns'] += len(pl[3])
            c['worker_turns'] += len(pl[2])
            c['no_tree_no_recruit_money_turns'] += pl[0] < 30 and not pl[3]
            for q in old[1].values():
                # For the default configuration, all cargo landing at a base accrues
                # to its owner, including collision pickups and ties on the base.
                landed = sum(u[2] for u in groups.get(q, []))
                if landed > 0:
                    c['positive_base_arrivals'] += 1
                    c['arriving_cargo'] += landed
            for uid, (q, load, role) in pl[2].items():
                if role != 'COLLECTOR':
                    continue
                hist = visited[side].setdefault(uid, collections.deque(maxlen=5))
                if uid not in old[2]:
                    hist.clear()
                hist.append((q, load))
                if len(hist) < 5:
                    continue
                c['collector_windows'] += 1
                positions = [p for p, _ in hist]
                loads = [v for _, v in hist]
                offbase = not any(p in old[1].values() or p in before[1 -
                                  side][1].values() for p in positions)
                if not offbase or max(loads) - min(loads) > 1:
                    continue
                if len(set(positions)) == 1:
                    c['offbase_still_no_gain_4'] += 1
                elif positions[0] == positions[2] == positions[4] and positions[1] == positions[3]:
                    c['offbase_alternating_no_gain_4'] += 1
    return {'seed': record['seed'], 'v11_seat': rank, 'turns': record['turns'], 'phase': {
        k: {'v11': v[rank], 'v10': v[1 - rank]} for k, v in by_phase.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    args = p.parse_args()
    with gzip.open(args.archive, 'rt') as f:
        records = [json.loads(line) for line in f]
    sha = json.loads((here.parent / 'vs-v10' / 'protocol.json').read_text())['candidate']['sha256']
    rs = [run(r, sha) for r in records if r['status'] == 'completed']
    aggregated = {}
    for period in ('first50', '51to150', 'after150', 'all'):
        ag = {}
        for label in ('v11', 'v10'):
            counts = collections.Counter()
            for r in rs:
                for k, pair in r['phase'].items():
                    if period == 'all' or period == k:
                        counts.update(pair[label])
            ag[label] = {'turns': counts['turns'], 'cargo_arriving_per_turn': round(counts['arriving_cargo'] / counts['turns'], 2),
                         'low_cash_treeless_pct': round(100 * counts['no_tree_no_recruit_money_turns'] / counts['turns'], 2),
                         'mean_workers': round(counts['worker_turns'] / counts['turns'], 2), 'mean_trees': round(counts['tree_turns'] / counts['turns'], 2),
                         'alternating_pct': round(100 * counts['offbase_alternating_no_gain_4'] / max(1, counts['collector_windows']), 2),
                         'still_pct': round(100 * counts['offbase_still_no_gain_4'] / max(1, counts['collector_windows']), 2)}
        aggregated[period] = ag
    (here / 'duel-behavior.json').write_text(json.dumps(
        {'aggregate': aggregated, 'per_game': rs}, indent=1) + '\n')
    print(aggregated)


if __name__ == '__main__':
    main()

"""Compare realized early economy on teacher demonstrations and the frozen duel."""
import argparse
import gzip
import json
import statistics
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent))
from policy import ACTIONS, LAND
from benchmark import configure_engine, new_game

configure_engine()
from zerosum_env.envs.carbon import carbon


def early(label, game, seat, boards, actions):
    trees = [t for t in range(1, 51) if boards[t][seat][3]]
    hire3 = [t for t in range(1, 51) if len(boards[t][seat][2]) >= 3]
    money = []
    for t in range(50):
        own = boards[t][seat]
        homes = list(own[1].values())
        deposit = 0
        for side, pl in enumerate(boards[t]):
            for uid, (p, cargo, _) in pl[2].items():
                end = int(LAND[p, ACTIONS.index(actions[t][side].get(uid, 'NONE'))])
                if end in homes:
                    deposit += cargo
        if deposit > 0:
            money.append(t + 1)
    pl = boards[50][seat]
    return {'group': label, 'game': game, 'seat': seat, 'tree_at': min(trees) if trees else None,
            'deposit_at': min(money) if money else None, 'three_workers_at': min(hire3) if hire3 else None,
            'cash50': pl[0], 'trees50': len(pl[3]), 'workers50': len(pl[2]),
            'ten_to_fifty_low_cash_no_trees': sum(boards[t][seat][0] < 30 and not boards[t][seat][3] for t in range(10, 51))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cache', type=Path)
    a = ap.parse_args()
    src = {(r['id'], r['game']): r for r in json.loads(
        (HERE.parent / 'sources.json').read_text())['games']}
    rows = []
    for r in json.loads((HERE.parent / 'splits.json').read_text()):
        if r['style'] != 0:
            continue
        with gzip.open(a.cache / src[r['id'], r['game']]['file']) as f:
            frames = json.load(f)['steps'][:51]
        rows.append(early('Athena_' + r['fold'], r['stem'], r['seat'], [fr[0]['observation']['players'] for fr in frames],
                          [[s['action'] or {} for s in fr] for fr in frames[1:]]))
    packed = HERE.parent / 'vs-v10' / 'standard.jsonl.gz'
    with gzip.open(packed, 'rt') as f:
        for l in f:
            r = json.loads(l)
            state, env = new_game(r['seed'], 300)
            boards = [state[0].observation.players]
            acts = []
            for ac, cash in r['actions_and_post_cash'][:50]:
                acts.append(ac)
                for st, action in zip(state, ac):
                    st.action = action
                carbon.compute_next_board(state, env)
                boards.append(state[0].observation.players)
                assert all(abs(boards[-1][i][0] - cash[i]) < .005 for i in (0, 1))
            assert len(boards) == 51
            for seat in (0, 1):
                rows.append(early(r['players'][seat]['name'], r['seed'], seat, boards, acts))
    agg = {}
    for group in sorted({r['group'] for r in rows}):
        subset = [r for r in rows if r['group'] == group]
        v = {'games': len(subset)}
        for k in ('cash50', 'trees50', 'workers50'):
            v[k] = round(statistics.mean(r[k] for r in subset), 2)
        for k in ('deposit_at', 'tree_at', 'three_workers_at'):
            seen = [r[k] for r in subset if r[k] is not None]
            v[k] = {'by50': len(seen), 'median_reached': statistics.median(seen) if seen else None}
        v['low_cash_no_tree_pct_10_50'] = round(
            sum(r['ten_to_fifty_low_cash_no_trees'] for r in subset) / (41 * len(subset)) * 100, 2)
        agg[group] = v
    (HERE /
     'opening.json').write_text(json.dumps({'aggregates': agg, 'samples': rows}, indent=1) + '\n')
    print(agg)


if __name__ == '__main__':
    main()

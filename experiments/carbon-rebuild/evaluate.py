"""Validate paired full matches, replay the recorded actions, and save the evidence."""
from collections import defaultdict
from hashlib import sha256
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import benchmark

benchmark.limit_math_threads()
benchmark.configure_engine()
from zerosum_env.envs.carbon import carbon
from arena import engine_fingerprint

V9 = "83bc00ca52ba42ece876830649c9bc488105e763179b62018558f555bb94fa9c"
PUBLIC = "913703805ff3332f203d2ab9752a1b29b4e95928715d160cb525651c2a124943"


def check(game, candidate, opponent):
    assert game['engine_sha256'] == engine_fingerprint(carbon)
    a, b = game['players']
    assert {a['sha256'], b['sha256']} == {candidate, opponent} and candidate != opponent
    me = int(b['sha256'] == candidate)
    full = (game['turns'] == 299 and game['episode_steps'] == 300 and
            game['status'] == 'completed' and all(p['failure'] is None for p in (a, b)))
    row = {k: game[k] for k in ('seed', 'layout_sha256', 'players', 'status', 'scores', 'turns')}
    row.update(seat=me, counted=full)
    if not full:
        return row
    state, env = benchmark.new_game(game['seed'], 300)
    board = state[0].observation
    layout = [15, board.full_carbon, [sorted(p[1].values()) for p in board.players]]
    assert sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest() == game['layout_sha256']
    assert len(game['actions_and_post_cash']) == 299
    losses = [0., 0.]
    deaths = [0, 0]
    margins = {}
    for t, (actions, expected) in enumerate(game['actions_and_post_cash'], 1):
        prev = state[0].observation.players
        for i, player in enumerate(state):
            benchmark.validate_actions(actions[i], prev[i])
            player.action = actions[i]
        carbon.compute_next_board(state, env)
        after = state[0].observation.players
        assert [p[0] for p in after] == expected, (game['seed'], t, expected)
        for i in (0, 1):
            for wid, (_, load, kind) in prev[i][2].items():
                if wid not in after[i][2] and kind == 'COLLECTOR':
                    losses[i] += load
                    deaths[i] += 1
        if t in (50, 100, 150, 190, 250, 299):
            margins[t] = round(expected[me] - expected[1-me], 2)
    assert game['scores'] == [p.reward for p in state]
    assert game['winner'] == (None if expected[0] == expected[1] else int(expected[1] > expected[0]))
    row.update(margin=margins[299], cash_margins=margins, dead_cargo=[round(v, 2) for v in losses],
               lost_existing_collectors=deaths)
    return row


def report(data, candidate, opponent, seeds):
    rows = [check(json.loads(line), candidate, opponent) for line in data.splitlines()]
    assert sorted((r['seed'], r['seat']) for r in rows) == sorted((s, i) for s in seeds for i in (0, 1))
    rows.sort(key=lambda r: (r['seed'], r['seat']))
    pairs = defaultdict(list)
    for r in rows:
        pairs[r['seed']].append(r)
    assert all(a['layout_sha256'] == b['layout_sha256'] for a, b in pairs.values())
    assert len({a['layout_sha256'] for a, b in pairs.values()}) == len(seeds)
    counted = [r for pair in pairs.values() if all(r['counted'] for r in pair) for r in pair]
    for row in rows:
        row['counted'] = row in counted
    summary = dict(games=len(counted), excluded=len(rows)-len(counted))
    if counted:
        summary.update(wins=sum(r['margin'] > 0 for r in counted),
                       draws=sum(r['margin'] == 0 for r in counted),
                       mean_margin=round(mean(r['margin'] for r in counted), 2),
                       positive_pairs=sum(a['margin'] + b['margin'] > 0 for a, b in pairs.values() if a['counted']),
                       mean_dead_cargo_us_them=[round(mean(r['dead_cargo'][r['seat'] ^ k] for r in counted), 1)
                                                for k in (0, 1)])
    return dict(candidate=candidate, opponent=opponent, summary=summary, rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--interrupted', action='store_true',
                   help='archive unpaired records separately if a batch was interrupted')
    p.add_argument('source', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('opponent', choices=('v9', 'public'))
    p.add_argument('seeds', type=int, nargs='+')
    args = p.parse_args()
    data = args.source.read_bytes()
    if args.source.suffix == '.gz':
        data = gzip.decompress(data)
    seeds, paired, unpaired = args.seeds, data, []
    if args.interrupted:
        lines = data.splitlines(keepends=True)
        games = [json.loads(line) for line in lines]
        counts = {s: sum(g['seed'] == s for g in games) for s in seeds}
        assert all(g['seed'] in seeds for g in games) and max(counts.values()) <= 2
        seeds = [s for s in seeds if counts[s] == 2]
        paired = b''.join(line for g, line in zip(games, lines) if g['seed'] in seeds)
        unpaired = [{k:v for k,v in g.items() if k != 'actions_and_post_cash'}
                    for g in games if g['seed'] not in seeds]
    result = report(paired, sha256(args.candidate.read_bytes()).hexdigest(),
                    V9 if args.opponent == 'v9' else PUBLIC, seeds)
    if args.interrupted:
        result['unpaired_excluded'] = unpaired
    out = Path(__file__).parent / args.source.name.split('.')[0]
    out.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    if args.source.suffix != '.gz':
        out.with_suffix('.jsonl.gz').write_bytes(gzip.compress(data, mtime=0))
    print(result['summary'])
    for r in result['rows']:
        print(r['seed'], r['seat'], r['turns'], r.get('margin'), r.get('dead_cargo'),
              round(r['players'][r['seat']]['max_act_seconds'], 3))

"""Snapshot a public strategy by ID and reconstruct all complete cash ledgers."""
from pathlib import Path
from statistics import mean, median
from collections import Counter
from datetime import datetime, timezone, timedelta
import gzip
import json
import sys
import importlib.util
spec = importlib.util.spec_from_file_location('kunlun_study', Path(__file__).resolve().parent.parent/'kunlun/study.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)

YIG = '439bfeacde3d9d5239aa0e408e97c501'
SITE = 'https://117.72.210.134'
study.ID = YIG
study.WINDOWS += [(100, 150), (150, 200), (200, 250)]


def load(folder):
    board = study.read(folder/'board.json')
    matches = study.read(folder/'games.json')
    assert matches['next_offset'] is None
    summaries = [study.read(folder/'summary'/(x['id']+'.json')) for x in matches['matches']]
    names = {p['id'] for x in summaries for p in x['metadata']['strategies'].values()}
    ranks = {x['id']: {k: x.get(k) for k in ('name', 'board', 'board_rank', 'is_public', 'games', 'wins',
             'draws', 'author', 'ranking_phase', 'placement_target', 'status', 'rating', 'rating_sd')}
             for x in board['strategies']+board['extra'] if x['id'] in names}
    stamp = datetime.fromtimestamp((folder/'board.json').stat().st_mtime, timezone(timedelta(hours=8)))
    info = dict(board=SITE+'/api/leaderboard', time=stamp.isoformat(timespec='seconds'), ranks=ranks,
                matches=SITE+'/api/matches?compact=1&limit=100&strategy='+YIG)
    (folder/'ranks.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n')
    raw = b''.join((json.dumps(s, ensure_ascii=False, separators=(',', ':'))+'\n').encode() for s in summaries)
    (folder/'official.jsonl.gz').write_bytes(gzip.compress(raw, mtime=0))


def prices(data):
    # Opening a turn sets a single price for each player, before age-50
    # removals. Transfer keeps the birth turn. Check *every* sampled tree count.
    from collections import defaultdict
    moves = defaultdict(list)
    for t, kind, owner, pos, *_ in data['events']:
        if kind in ('plant', 'seize'):
            moves[t].append((owner, kind, pos))
    counts = {t: (a[3], b[3]) for t, a, b, _ in data['samples']}
    forest, result = {}, []
    for t in range(1, data['metadata']['steps']+1):
        owners = {s for s, birth in forest.values()}
        forest = {p: (s, birth) for p, (s, birth) in forest.items() if t-birth < 50}
        price = 20 + 5 * (1.235 ** len(forest))
        for s, kind, p in moves[t]:
            if kind == 'plant':
                assert p not in forest
                forest[p] = (s, t)
                result.append((t, s, price if s in owners else 20., kind))
            else:
                assert forest[p][0] != s
                forest[p] = (s, forest[p][1])
                result.append((t, s, 20., kind))
        if t in counts:
            assert tuple(sum(s == i for s, _ in forest.values()) for i in range(2)) == counts[t]
    return result


def observe(data, ranks):
    row = study.game(data)
    meta = data['metadata']
    opp = meta['strategies'][meta['order'][1-row['seat']]]['id']
    row.update(opp_id=opp, rank=ranks.get(opp, {}).get('board_rank'), board=ranks.get(opp, {}).get('board'),
               statuses=meta['statuses'], url=SITE+'/api/summary/'+row['id']+'/'+str(row['game']))
    if row['turns'] != 299:
        return row
    costs = prices(data)
    row['planting'] = {}
    for start, end in study.WINDOWS:
        k = f'{start}-{end}'
        spend = [sum(a for t, s, a, kind in costs if s == seat and start < t <= end)
                 for seat in (row['seat'], 1-row['seat'])]
        n = [sum(kind == 'plant' for t, s, a, kind in costs if s == seat and start < t <= end)
             for seat in (row['seat'], 1-row['seat'])]
        row['planting'][k] = dict(spend=[round(v, 2) for v in spend], planted=n,
                                  gross_gap=round(row['stages'][k]['tree_net']+spend[0]-spend[1], 2))
    row['flows'] = {}
    for start, end in ((0, 100), (100, 220), (220, 299), (0, 299)):
        pair = []
        for seat in (row['seat'], 1-row['seat']):
            events = [e for e in data['events'] if start < e[0] <= end]
            deposits = [e[3] for e in events if e[1] == 'deposit' and e[5] == seat]
            loads = [e[4] for e in events if e[1] == 'death' and e[2] == seat and e[3] == 'collector' and e[4] is not None]
            samples = [r[seat+1] for r in data['samples'] if start < r[0] <= end]
            pair.append(dict(trips=len(deposits), delivered=sum(deposits), dead_load=sum(loads),
                             lost100=sum(x >= 100 for x in loads), big=sum(x >= 100 for x in deposits),
                             collectors=mean(x[1] for x in samples), planters=mean(x[2] for x in samples),
                             trees=mean(x[3] for x in samples), cargo=mean(x[4] for x in samples)))
        row['flows'][f'{start}-{end}'] = pair
    return row


def measure(rows):
    report = study.group(rows)
    report.update(openings=Counter('+'.join(r['opening']) for r in rows),
                  seats=Counter(str(r['seat']) for r in rows),
                  min_margin=min(r['cash']['299'] for r in rows),
                  sec=round(mean(r['time'][0] for r in rows), 4),
                  flow={}, ahead={}, margin={}, cargo={})
    for step in ('50', '100', '150', '200', '220', '250', '299'):
        report['margin'][step] = round(mean(r['cash'][step] for r in rows), 2)
        report['cargo'][step] = round(mean(r['cargo'][step] for r in rows), 2)
    for period in rows[0]['flows']:
        report['flow'][period] = []
        for i in (0, 1):
            group = [r['flows'][period][i] for r in rows]
            values = {k: round(mean(a[k] for a in group), 3) for k in group[0]}
            values['per_deposit'] = round(sum(a['delivered'] for a in group)/max(1,sum(a['trips'] for a in group)), 3)
            report['flow'][period].append(values)
        report['ahead'][period] = {k: sum(r['stages'][period][k] > 0 for r in rows)
                                   for k in ('bank', 'tree_net', 'margin', 'spend', 'dead_cargo', 'bank_and_cargo_change')}
    report['planting'] = {}
    for k in rows[0]['planting']:
        report['planting'][k] = {f: [round(mean(r['planting'][k][f][s] for r in rows), 2)
                                     for s in (0, 1)] for f in ('spend', 'planted')}
        report['planting'][k]['gross_gap'] = round(mean(r['planting'][k]['gross_gap'] for r in rows), 2)
    return report


def calculate(folder):
    ranks = study.read(folder/'ranks.json')['ranks']
    rows = [observe(json.loads(line), ranks) for line in gzip.open(folder/'official.jsonl.gz')]
    assert len({(r['id'],r['game']) for r in rows}) == len(rows) == ranks[YIG]['games']
    assert sum(r['win'] for r in rows) == ranks[YIG]['wins']
    full = [r for r in rows if r['turns'] == 299 and set(r['statuses'].values()) == {'DONE'}]
    top = [r for r in full if r['board'] == 'heavy' and r['rank'] and r['rank'] <= 10]
    return dict(total=len(rows), others=len({r['opp_id'] for r in rows}), full=measure(full),
                top10=measure(top), top5=measure([r for r in top if r['rank'] <= 5]), games=rows)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    if '--collect' in sys.argv:
        load(folder)
    stats = calculate(folder)
    out = folder/'study.json'
    if '--verify' in sys.argv:
        assert study.read(out) == stats
    else:
        out.write_text(json.dumps(stats, indent=2, ensure_ascii=False)+'\n')
    print(stats['total'], stats['others'])
    for key in ('full', 'top10', 'top5'):
        g = stats[key]
        print(key, g['n'], g['lead'], g['openings'], g['first'], g['sec'], g['min_margin'])
        print(g['margin'], g['cargo'])
        for t in ('0-100', '100-220', '220-299', '0-299'):
            print(t, [round(g['stages'][t][k]) for k in ('margin','bank','spend','tree_net','dead_cargo','bank_and_cargo_change')])

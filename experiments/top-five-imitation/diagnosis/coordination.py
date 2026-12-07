"""Measure whole-team agreement on Athena's held-out observations, using the shipped entry."""
import argparse
import collections
import gzip
import importlib.util
import json
from pathlib import Path

here = Path(__file__).resolve().parent
expert = here.parent
p = argparse.ArgumentParser()
p.add_argument('cache', type=Path)
args = p.parse_args()
spec = importlib.util.spec_from_file_location('shipped_v11', expert / 'submission.py')
v11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v11)
src = {(r['id'], r['game']): r for r in json.loads((expert / 'sources.json').read_text())['games']}
rows = []
for r in json.loads((expert / 'splits.json').read_text()):
    if r['fold'] != 'test' or r['style'] != 0:
        continue
    seat = r['seat']
    source = src[r['id'], r['game']]
    with gzip.open(args.cache / source['file']) as f:
        g = json.load(f)
    stats = collections.defaultdict(collections.Counter)
    for before, after in zip(g['steps'], g['steps'][1:]):
        obs = before[0]['observation']
        public = {'step': obs['step'], 'player': seat, 'carbon': before[seat]['observation']['carbon'],
                  'players': obs['players'], 'trees': obs['trees']}
        chosen = v11.agent(public, g['configuration'])
        target = after[seat]['action'] or {}
        pl = obs['players'][seat]
        uids = list(pl[2])
        if len(uids) < g['configuration']['workerLimit'] and pl[0] >= min(
                g['configuration']['recCollectorCost'], g['configuration']['recPlanterCost']):
            uids += list(pl[1])
        if not uids:
            continue
        correct = sum(chosen.get(u) == target.get(u) for u in uids)
        n = len(uids)
        for label in (
                'all', '9+ workers' if len(pl[2]) >= 9 else ('5-8 workers' if len(pl[2]) >= 5 else '0-4 workers')):
            s = stats[label]
            s['turns'] += 1
            s['team_exact'] += correct == n
            s['unit_orders'] += n
            s['unit_correct'] += correct
    rows.append({'id': r['id'], 'seat': seat, 'layout': r['layout'], 'stats': stats})
totals = collections.defaultdict(collections.Counter)
for r in rows:
    for k, s in r['stats'].items():
        totals[k].update(s)
(here /
 'coordination.json').write_text(json.dumps({'totals': totals, 'maps': rows}, indent=1) + '\n')
print(dict(totals))

"""Run paired official-engine rollout batches to completion without live output."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('candidate', type=Path)
parser.add_argument('baseline', type=Path)
parser.add_argument('--name', required=True)
parser.add_argument('--jobs', type=int, default=2)
args = parser.parse_args()
cd = hashlib.sha256(args.candidate.read_bytes()).hexdigest()
bd = hashlib.sha256(args.baseline.read_bytes()).hexdigest()
assert bd == '83bc00ca52ba42ece876830649c9bc488105e763179b62018558f555bb94fa9c'
env = dict(os.environ, CARBON_DEBUG='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
           VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1')
for stage, n in [('screen', 4), ('confirm', 8)]:
    seeds = [int.from_bytes(hashlib.sha256(f'carbon5-20261207/{args.name}/{stage}/{i}'.encode()).digest()[:4],'big') for i in range(n)]
    stem = here / 'results' / f'{args.name}-{stage}'
    records = {}
    for attempt in range(3):
        remaining = [s for s in seeds if (s, 0) not in records or (s, 1) not in records]
        if not remaining:
            break
        path = Path(f'{stem}-{attempt}.jsonl')
        if not path.exists():
            cmd = [sys.executable, str(root/'scripts'/'selfplay.py'), '--candidate',str(args.candidate),
                   '--baseline', str(args.baseline),'--seeds',*map(str, remaining), '--steps', '300',
                   '--jobs', str(args.jobs if not attempt else 1), '--output', str(path)]
            subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, check=True)
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r['status'] != 'completed' or r['turns'] != 299:
                continue
            h = [p['sha256'] for p in r['players']]
            assert set(h) == {bd, cd}
            seat = h.index(cd)
            margin = round(r['scores'][seat] - r['scores'][1-seat], 2)
            records.setdefault((r['seed'],seat),(margin, r['map_sha256']))
    pairs = []
    for seed in seeds:
        if (seed,0) in records and (seed,1) in records:
            a, b = records[seed,0], records[seed,1]
            assert a[1] == b[1]
            pairs.append({'seed':seed,'map':a[1],'seat0':a[0],'seat1':b[0]})
    vals = [p[k] for p in pairs for k in ('seat0','seat1')]
    wins = sum(v > 0 for v in vals)
    good_maps = sum(p['seat0']+p['seat1'] > 0 for p in pairs)
    by_seat = [round(sum(p[k] for p in pairs),2) for k in ('seat0','seat1')]
    advance = (len(pairs)==n and wins > n and good_maps > n/2 and sum(vals)>0
               and (stage == 'screen' or min(by_seat)>0))
    result = {'baseline': bd,'candidate': cd, 'stage':stage,'planned_maps':n,'pairs':pairs,'wins':wins,
              'losses':sum(v<0 for v in vals),'draws':vals.count(0),'positive_maps':good_maps,
              'mean_margin':round(statistics.mean(vals),2) if vals else None,
              'total_margin_by_seat':by_seat,'advance': advance}
    Path(f'{stem}-summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(stage,{k:v for k,v in result.items() if k not in ('pairs','candidate','baseline')},flush=True)
    if not advance:
        break

"""One cold process per strategy, identical observation stream, no engine in process."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time
import os

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import benchmark


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1048576 if sys.platform == 'darwin' else 1024)


def snapshot():
    current = int(subprocess.check_output(['ps', '-o', 'rss=', '-p', str(os.getpid())]))
    return dict(rss_mib=current/1024, peak_mib=peak())


def prepare(folder, dest):
    row = next(r for r in json.loads((ROOT/'experiments/orbit-v2/manifest.json').read_text())
               if r['split'] == 'valid' and all(r['ranks']))
    raw = (folder / row['file']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row['sha256']
    doc = json.loads(gzip.decompress(raw))
    with dest.open('w') as f:
        print(json.dumps([row['file'], doc['configuration']]), file=f)
        for t, frame in enumerate(doc['steps'][:-1]):
            ob = frame[0]['observation']
            print(json.dumps(dict(player=0, step=t, remainingOverageTime=5,
                                  **{k: ob[k] for k in ('carbon','players','trees')})), file=f)


def run(path, fixture, budget):
    benchmark.limit_math_threads()
    benchmark.configure_engine()
    with fixture.open() as f:
        replay, cfg = json.loads(next(f))
        result = dict(platform=sys.platform, replay=replay, strategy=path.name, before=snapshot())
        t0 = time.perf_counter()
        policy = benchmark.load_strategy('profiled', path, source=path.read_bytes())
        result.update(load_s=time.perf_counter()-t0, loaded=snapshot())
        if budget:
            policy.BUDGET = (*budget, policy.BUDGET[2])
            result['override'] = list(policy.BUDGET)
        times = []
        for line in f:
            ob = json.loads(line)
            start = time.perf_counter()
            actions = policy.agent(ob, cfg)
            times.append(time.perf_counter()-start)
            benchmark.validate_actions(actions, ob['players'][0])
            if len(times) == 10:
                result['warm'] = snapshot()
        assert len(times) == 299
        result.update(end=snapshot(), steps=len(times), mean_ms=statistics.mean(times)*1000,
                      p95_ms=sorted(times)[284]*1000, max_ms=max(times)*1000,
                      slow=sum(t>1 for t in times), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('--prepare', type=Path, help='public replay snapshot directory')
    parser.add_argument('--strategy', type=Path)
    parser.add_argument('--budget', type=int, nargs=2, help='override G2 plan and reply counts')
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.fixture)
    else:
        run(args.strategy, args.fixture, args.budget)

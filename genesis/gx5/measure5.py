"""Cold standalone fixture plus non-invasive counts of active scorers."""
from pathlib import Path
import sys
sys.path.insert(1, str(Path(__file__).resolve().parent.parent/'gx4'))
import profile4
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from pack5 import pack, path, MODS


def measure(file, fixture):
    loader = profile4.benchmark.load_strategy
    counts = dict(evaluated=0, nonconstant=0, proposals=0)
    def observe(*args, **kwargs):
        m = loader(*args, **kwargs)
        price, propose = m._X5.price, m._X5.propose
        def cost(self, *params):
            x = price(self, *params)
            counts['evaluated'] += 1
            counts['nonconstant'] += int(float(x.max()-x.min()) > 1.e-7)
            return x
        def bid(self, *params):
            counts['proposals'] += 1
            return propose(self, *params)
        m._X5.price, m._X5.propose = cost, bid
        return m
    profile4.benchmark.load_strategy = observe
    try:
        result = profile4.check(file, fixture, False)
    finally:
        profile4.benchmark.load_strategy = loader
    assert counts['nonconstant'] > 0 and counts['proposals'] > 0
    result['x5'] = counts
    return result


def profiles(out, base, fixture, names):
    def one(name):
        target = out/('memory-'+name+'.json')
        spec = pack(base, name, path(out, name))
        if not target.exists():
            subprocess.run([sys.executable, __file__, path(out, name), fixture, target, '--child'], check=True)
        data = json.loads(target.read_bytes())
        assert data['sha256'] == spec['sha256'] and data['steps'] == 299
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(one, names))


if __name__ == '__main__':
    f, b, dest = map(Path, sys.argv[1:4])
    if '--child' in sys.argv:
        profile4.write(dest, measure(f, b))
    else:
        profiles(f, b, dest, sys.argv[4:] or [*MODS, ''.join(MODS)])
        print('Fixture pass.')

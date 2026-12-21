"""Freeze the deployable pool, including every possible D, before playing."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys
from bundle4 import HERE, build

LABELS = ('A', 'B', 'C', 'E', 'ABC', 'AB', 'BC', 'AC')


def candidate(folder, name):
    return folder/('Genesis-X4-'+name+'.py')


def prepare(folder, x2, kunlun, fixture):
    entries = {n: build(kunlun if n == 'E' else x2, n, candidate(folder, n)) for n in LABELS}

    def profile(n):
        out = folder/('memory-'+n+'.json')
        f = kunlun if n == 'Tingchao' else candidate(folder, n)
        if not out.exists():
            subprocess.run([sys.executable, HERE/'profile4.py', f, fixture, out], check=True)
        return json.loads(out.read_bytes())

    with ThreadPoolExecutor(5) as pool:
        profiles = list(pool.map(profile, (*LABELS, 'Tingchao')))
    for n, p in zip(LABELS, profiles):
        assert entries[n]['sha256'] == p['sha256']
    print('Standalone files and masked fixture complete.')


if __name__ == '__main__':
    prepare(*map(Path, sys.argv[1:]))

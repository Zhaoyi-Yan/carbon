"""Build the offline comparison page without third party assets."""
import csv
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def table(name):
    with (ROOT/'evidence'/(name+'.csv')).open() as source:
        return list(csv.DictReader(source))


def index(name):
    return {(r['panel'],r['case']): r for r in table(name)}


def build():
    marks, lag = index('marks'), index('lag')
    data = []
    for r in table('hindsight'):
        k = r['panel'],r['case']
        values = {**r, **marks.get(k, {}), **lag.get(k, {})}
        data.append({key: value for key,value in values.items() if not key.startswith('correction_')})
    assert len(data)==214 and len(marks)==190
    src = json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    return (ROOT/'view.in').read_text().replace('/*DATA*/',src)


if __name__ == '__main__':
    dest = ROOT/'results.html'
    if '--verify' in sys.argv:
        assert dest.read_text()==build()
    else:
        dest.write_text(build())

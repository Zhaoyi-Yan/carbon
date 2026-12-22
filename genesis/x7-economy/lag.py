"""Attribute recorded 6-to-20-step reversals; diagnostics only, no agent is called."""
from concurrent.futures import ProcessPoolExecutor
import csv
from audit import branches, emit
from cases import FORK, OUT, records, pairs, playlog
from replay import fleet, trace
from economy import H


def charge(b, t, side):
    # Tag the cargo AFTER the common evaluation step just as in ledger.py.
    # First-step receipts cancel in the difference between the two endpoints.
    sign = (1, -1) if side == 0 else (-1, 1)
    early, late = 5, 19
    ret = {}
    for h in (early, late):
        def difference(key):
            return sum(sign[i] * b.diff(t, h, i, key) for i in (0, 1))
        close = difference('net')
        hiring = -difference('hire')
        planting = -difference('invest')
        bank = difference('bank')
        ret[h] = dict(cash=close, safe=0., contested=0., fresh=bank,
                      gross=close-hiring-planting-bank, investment=planting, hiring=hiring)
    for owner in (0, 1):
        for u, (_, c) in fleet(b.frames[t][owner]).items():
            if not c:
                continue
            for h, end in trace(b.flows, t, u, owner, c, [early, late]).items():
                assert abs(sum(end['tree']) + sum(end['bank']) + end['ground'] + end['carried'] - c) < .00001
                for k, v in enumerate(end['bank']):
                    team = k // 2
                    kind = 'contested' if end['lost'] or team != owner else 'safe'
                    ret[h][kind] += sign[team] * v
                    ret[h]['fresh'] -= sign[team] * v
    return {f: ret[late][f] - ret[early][f] for f in ret[late]}


def snapshot(book, t, side):
    # An explicit hindsight probe. What would we see *if* we reached step six?
    out = {}
    for h in (1, 6):
        p = book.frames[t+h]
        def cargo(i):
            return sum(c for _, c in fleet(p[i]).values())
        out['cargo'+str(h)] = cargo(side) - cargo(1-side)
        if h == 6:
            forecast = book.estimate(t+h, side)[H.index(5)]
            for k in ('bank', 'net'):
                out[k+'6'] = forecast[side][k] - forecast[1-side][k]
    return out


def replay(job):
    meta, prefix, arms, early, late = job
    books = [playlog(meta['seed'], prefix + arm) for arm in arms]
    base, alt = [charge(book, meta['t']+1, meta['side']) for book in books]
    a, b = [snapshot(book, meta['t'], meta['side']) for book in books]
    marks = {k: b[k] - a[k] for k in a}
    delta = {k: alt[k]-base[k] for k in base}
    assert abs(delta.pop('cash') - (late-early)) < .00001
    assert abs(sum(delta.values()) - (late-early)) < .00001
    direction = (early < 0) - (early > 0)
    return dict(panel=meta['panel'], case=meta['case'], seed=meta['seed'], seat=meta['side'],
                t=meta['t'], early=early, late=late, flip=int(early * late < 0), toward_trailer=direction,
                **delta), marks


def jobs():
    with (OUT/'hindsight.csv').open() as file:
        times = {(r['panel'], int(r['case'])): r for r in csv.DictReader(file)}
    raw = {k: list(records(path)) for k, path in FORK.items()}
    for meta, prefix, _, _ in pairs():
        row = times[meta['panel'], meta['case']]
        if not row['after_20']:
            continue
        arms = branches(raw[meta['panel']], meta)
        yield meta, prefix, [[line[:2] for line in a[:20]] for a in arms], float(row['after_6']), float(row['after_20'])


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(replay, list(jobs()), chunksize=4))
    assert len(rows) == 190
    emit('lag', [x for x, _ in rows])
    keys = ['panel', 'case', 'seed', 'seat', 't']
    emit('marks', [{**{k: x[k] for k in keys}, **marks} for x, marks in rows])
    print('Reconciled 190 archived pairs at steps 6 and 20.')

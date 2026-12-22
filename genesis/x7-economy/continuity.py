"""Paired, post-hoc asset snapshots and decomposition. Build from saved values only."""
import csv
import numpy as np
from audit import OUT, emit, grade


def load(name):
    with (OUT/(name+'.csv')).open() as f:
        return {(r['panel'],r['case']): r for r in csv.DictReader(f)}


def run():
    lag, marks, cash = map(load, ('lag','marks','hindsight'))
    assert lag.keys() == marks.keys() == {k for k,v in cash.items() if v['after_20']}
    cohort = []
    for key, item in lag.items():
        assert len({source[key]['seed'] for source in (lag, marks, cash)}) == 1
        assert item['early'] == cash[key]['after_6'] and item['late'] == cash[key]['after_20']
        cohort.append({**cash[key], **item, **marks[key], "seed": int(item["seed"])})
    roll, value = [], []
    for panel in ('all','x7','g6','g9','g12'):
        group = [r for r in cohort if panel == 'all' or r['panel'] == panel]
        def col(key):
            return np.array([float(r[key]) for r in group])
        for key, v in [('first',col('after_1')), ('face1',col('after_1')+col('cargo1')),
                       ('book5',col('book5')), ('joint5',col('joint5')),
                       ('cash6',col('early')), ('face6',col('early')+col('cargo6')),
                       ('bank6',col('early')+col('bank6')), ('net6',col('early')+col('net6'))]:
            ref = col('early') if key.endswith('6') else col('book5')
            d = grade(group, col('late'), v.round(5), ref)
            d['delta_vs_ref'] = d.pop('delta_vs_book')
            value.append(dict(panel=panel, score=key, **d))
        flip = col('early') * col('late') < 0
        assert np.array_equal(flip, col('flip'))
        def oriented(key):
            return (col(key) * col('toward_trailer'))[flip]
        bank = sum(oriented(k) for k in ('safe','contested','fresh'))
        assert np.allclose(oriented('late')-oriented('early'),
                           bank + oriented('gross') + oriented('investment') + oriented('hiring'), atol=.00001)
        for k in ('early','late','safe','contested','fresh','bank','gross','investment','hiring'):
            v = bank if k == 'bank' else oriented(k)
            roll.append(dict(panel=panel, field=k, n=len(group),
                             decisive=int((col('early')*col('late') != 0).sum()),
                             reversed=int(flip.sum()), mean=v.mean(), median=np.median(v),
                             positive=int((v > .00001).sum()),
                             needed=int((v >= oriented('late')-.00001).sum()) if k not in ('early','late') else ''))
    emit('swings', roll)
    emit('residuals', value)


if __name__ == '__main__':
    run()

"""Post-batch diagnostics. No observed future term is exposed to the predictor."""
from cases import OUT, FORK, LOCK, records, read
from evaluate import emit, summary, margin
import numpy as np


def branches(raw, row):
    """Recover the stored comparison from the untruncated branch files."""
    panel, case, side = row['panel'], row['case'], row['side']
    if panel == 'x7':
        choices = {r['arm']: r['steps'] for r in raw if r['id'] == case}
        arms = choices['original'], choices[row['mode']]
    else:
        r = raw[case - 1]
        assert r['seed'] == row['seed'] and side == r.get('seat', r.get('side'))
        pool = r['branches']
        if panel == 'g12':
            arms = pool['original'], pool['clear']
        else:
            arms = [v['steps'] for v in pool[:2]]
    return arms


def endpoints(raw, row):
    arms = branches(raw, row)
    side = row["side"]
    def score(arm, step):
        cash = arm[step - 1][1]
        return cash[side] - cash[1 - side]
    return {k: round(score(arms[1], k) - score(arms[0], k), 5)
            for k in (1, 4, 6, 10, 11, 20, 30) if k <= min(map(len, arms))}


def errors(p):
    """Signed correction to joint forecast if one component were known perfectly."""
    def arm(which, field):
        teams = next(x['teams'] for x in p[which]['results'] if x['h'] == 5)
        return margin([{field: t['truth'][field] - t['estimate'][field]}
                       for t in teams], field)
    def change(field):
        return arm('alt', field) - arm('base', field)
    old = change('bank') - next(
        margin([t['truth'] for t in a['teams']], 'fresh') -
        margin([t['truth'] for t in b['teams']], 'fresh')
        for a, b in zip(p['alt']['results'], p['base']['results']) if a['h'] == 5)
    diff = dict(old=old, fresh=change('fresh'), gross=change('gross'),
                investment=-change('invest'), hiring=-change('hire'))
    assert abs(sum(diff.values()) - change('net')) < .00005
    return {**diff, 'all_bank': old + diff['fresh'], 'tree': change('tree')}


def paired_gain(rows, x, y):
    # Bootstrap whole map seeds, retaining all related positions on a sampled map.
    ix = np.unique([r['seed'] for r in rows], return_inverse=True)[1]
    n = ix.max() + 1
    samples = np.random.default_rng(5211).multinomial(n, np.ones(n) / n, size=2000)
    value = (samples @ np.bincount(ix, weights=x - y)) / (samples @ np.bincount(ix))
    return np.quantile(value, [.025, .975])


def grade(rows, y, p, ref):
    gain = y * (p > 0)
    base = y * (ref > 0)
    low, high = paired_gain(rows, gain, base)
    return dict(n=len(y), maps=len(set(r['seed'] for r in rows)), different=int((y != 0).sum()),
                right=int((p * y > 0).sum()), wrong=int((p * y < 0).sum()),
                abstain=int(((p == 0) & (y != 0)).sum()), change=int(((p > 0) != (ref > 0)).sum()),
                avg_gain=gain.mean(), delta_vs_book=(gain - base).mean(), low=low, high=high)


def audit():
    assert read(OUT/'design.json') == LOCK
    raw = {k: list(records(path)) for k, path in FORK.items()}
    rows = []
    for p in records(OUT/'pairs.jsonl.gz'):
        labels = endpoints(raw[p['panel']], p)
        forecasts = {r['h']: r for r in summary(p)}
        main = forecasts[5]
        assert main['first'] == labels[1]
        assert all(r['actual'] == labels[h+1] for h, r in forecasts.items())
        row = {k: main[k] for k in ('panel', 'case', 'seed', 'seat', 't', 'mode', 'actor', 'opponent')}
        for k in (1, 4, 6, 10, 11, 20, 30):
            row['after_' + str(k)] = labels.get(k)
        for h in (3, 5, 10):
            for m in ('book', 'joint'):
                row[m + str(h)] = forecasts.get(h, {}).get(m)
        for term, amount in errors(p).items():
            row['correction_' + term] = round(amount, 5)
        rows.append(row)
    assert len(rows) == 214
    emit('hindsight', rows)
    def col(key):
        return np.array([r[key] for r in group])
    variants = []
    for panel in ('all', 'x7', 'legacy'):
        group = [r for r in rows if panel == 'all' or (r['panel'] == 'x7') == (panel == 'x7')]
        y = col('after_6')
        for term in ('none', 'old', 'fresh', 'gross', 'investment', 'hiring', 'all_bank', 'tree'):
            p = col('joint5')
            if term != 'none':
                p = (p + col('correction_' + term)).round(4)
            variants.append(dict(panel=panel, known=term, mae=np.abs(p-y).mean(),
                                 **grade(group, y, p, col('book5'))))
    emit('replacements', variants)
    follow = []
    for endpoint in (4, 6, 10, 11, 20):
        group = [r for r in rows if r['after_20'] is not None]
        assert len(group) == 190
        for method in ('book3', 'joint3', 'book5', 'joint5', 'book10', 'joint10',
                       'after_4', 'after_6', 'after_11'):
            follow.append(dict(endpoint=endpoint, method=method,
                               **grade(group, col('after_' + str(endpoint)), col(method), col('book5'))))
    emit('persistence', follow)
    print('Checked all immediate and future cash labels against original files. 190 comparable 20-step pairs.')


if __name__ == '__main__':
    audit()

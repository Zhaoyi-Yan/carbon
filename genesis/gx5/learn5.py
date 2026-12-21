"""Learn conditional opening targets from the archived public events, not from test maps."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = {
    'Yig-v2': (HERE.parent/'gx4/leader/official.jsonl.gz', '439bfeacde3d9d5239aa0e408e97c501'),
    'Tingchao': (HERE.parent/'kunlun/evidence/official.jsonl.gz', 'fde5a58cea402f9ee9c88787fb179f42')
}
NAMES = ['collectors', 'planters', 'trees', 'bank', 'trips', 'inventory']
SCALE = [9., 55., 2.1, 1.4, 3., 140., 3., 4.]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def observations(path, hero):
    features, labels, games, opponents = [], [], [], []
    for line in gzip.open(path):
        d = json.loads(line)
        m = d['metadata']
        assert d['complete'] and d['next_events_offset'] is None
        us = next(i for i, k in enumerate(m['order']) if m['strategies'][k]['id'] == hero)
        them = 1-us
        samples = {t: (a, b) for t, a, b, _ in d['samples']}
        for t in range(0, 100, 10):
            if t+10 not in samples:
                break
            own = samples[t][us]
            foe = samples[t][them]
            cash, nc, np_, nt, cargo = own
            _, c, p, tr, carry = samples[t+10][us]
            trips = [e[3] for e in d['events'] if t < e[0] <= t+10 and e[1] == 'deposit' and e[5] == us]
            features.append([t, min(160., cash), nc, np_, nt, cargo, foe[1], foe[3]])
            labels.append([c, p, tr, sum(trips), len(trips), carry])
            games.append(m['id'])
            opponents.append(m['strategies'][m['order'][them]]['id'])
    return np.round(features, 2), np.round(labels, 2), games, opponents


def fit():
    data = {}
    for name, (path, uid) in SOURCES.items():
        x, y, games, opponents = observations(path, uid)
        curve = {str(t+10): np.round(y[x[:, 0] == t].mean(axis=0), 3).tolist() for t in range(0, 100, 10)}
        data[name] = dict(source=digest(path), games=len(set(games)), windows=len(x), curve=curve)
        if name != 'Yig-v2':
            continue
        # Every match with the held-out opponent ID stays out of the fit.
        o = np.asarray(opponents)
        exclude = o[:, None] == o[None, :]
        d = ((x[:, None, :]-x[None, :, :])/SCALE)**2
        w0 = np.exp(-.5*d[:, :, 0])
        w1 = np.exp(-.5*d.sum(axis=2))
        def predict(w):
            v = np.where(exclude, 0., w)
            return (v @ y) / v.sum(axis=1)[:, None]
        base = predict(w0)
        local = .75*predict(w1)+.25*base
        mae = lambda q: np.abs(y-q).mean(axis=0)
        take = mae(local) < mae(base)
        validation = dict(opponents=len(set(opponents)), phase_mae=mae(base).round(4).tolist(),
                          conditional_mae=mae(local).round(4).tolist(), conditional=take.tolist())
        # Store prototypes only, without names, strategy IDs, rankings or game IDs.
        model = dict(x=x.tolist(), y=y.tolist(), conditional=take.astype(int).tolist(), scale=SCALE)
    return dict(inputs=data, columns=NAMES, leave_opponent_out=validation), model


if __name__ == '__main__':
    stats, model = fit()
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    for file, value in (('learning.json', stats), ('prototypes.json', model)):
        path = out/file
        if '--verify' in sys.argv or path.exists():
            assert json.loads(path.read_bytes()) == value
        else:
            path.write_text(json.dumps(value, indent=2 if file == 'learning.json' else None)+'\n')
    print(stats['leave_opponent_out'], stats['inputs']['Yig-v2']['windows'])

"""Feature/label separation and map-grouped split fixed by the public snapshot."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
from policy import History, MOVES, HIRES, CHANNELS, np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'experiments/orbit-v2/manifest.json'


def rows(split):
    pool = json.loads(MANIFEST.read_bytes())
    groups = {}
    for row in pool:
        assert groups.setdefault(row['layout'], row['split']) == row['split']
        if row['split'] == split and any(row['ranks']):
            yield row


def read(folder, row):
    raw = (folder / row['file']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row['sha256']
    doc = json.loads(gzip.decompress(raw))
    assert len(doc['steps']) == 300
    return doc['steps'], doc['configuration']


def view_at(frame, side, t):
    shared = frame[0]['observation']
    return dict(step=t, player=side, players=shared['players'], trees=shared['trees'],
                carbon=frame[side]['observation']['carbon'])


def targets(steps, side):
    diff = np.array([s[0]['observation']['players'][side][0] -
                     s[0]['observation']['players'][1-side][0] for s in steps])
    return np.stack([(diff[np.minimum(np.arange(299)+h, 299)]-diff[:-1])/scale
                     for h, scale in ((10, 160), (30, 300), (299, 850))], 1)


def build(folder, out, split):
    data = list(rows(split))
    n = 299*sum(bool(r) for row in data for r in row['ranks'])
    def alloc(name, dtype, *shape):
        return np.lib.format.open_memmap(out/f'{split}-{name}.npy', mode='w+', dtype=dtype, shape=(n,*shape))
    x, y, v = alloc('x', 'float16', CHANNELS, 15, 15), alloc('y', 'int8', 2, 15, 15), alloc('v', 'float32', 3)
    j = 0
    for row in data:
        steps, cfg = read(folder, row)
        for i, rank in enumerate(row['ranks']):
            if not rank:
                continue
            tracker = History()
            v[j:j+299] = targets(steps, i)
            for t, frame in enumerate(steps[:-1]):
                obs = view_at(frame, i, t)
                tracker.update(obs, cfg)
                x[j] = tracker.encode(obs, i, cfg)
                action = steps[t+1][i]['action'] or {}
                _, bases, workers, _ = obs['players'][i]
                y[j].fill(-1)
                for uid, (q, _, _) in workers.items():
                    y[j, 0].flat[q] = MOVES.index(action.get(uid, ''))
                for uid, q in bases.items():
                    y[j, 1].flat[q] = HIRES.index(action.get(uid, ''))
                j += 1
    assert j == n
    print(split, len(data), 'matches', j, 'positions')


if __name__ == '__main__':
    for split in ('train', 'valid', 'test'):
        build(Path(sys.argv[1]), Path(sys.argv[2]), split)

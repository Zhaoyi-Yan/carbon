"""Evaluate predictions using only the observer's permitted input at turn t."""
import argparse
import gzip
import json
from pathlib import Path
from types import ModuleType
from collections import defaultdict
import numpy as np
from train import features, HERE
from build import build


def samples(source, root, work):
    m = ModuleType('orbit')
    exec(compile(build(source.read_bytes()), 'orbit.py', 'exec'), m.__dict__)
    extract = features()
    weights = list(np.load(work/'head.npz').values())
    head = ModuleType('contact_head')
    exec((HERE/'head.py').read_text(), {'np':np, '_PARAMS':weights}, head.__dict__)
    for g in json.loads((work/'manifest.json').read_text()):
        if g['fold'] != 0:
            continue
        frames = json.loads(gzip.decompress((root/'replays'/f"{g['id']}-{g['game']}.json.gz").read_bytes()))['steps']
        for side, rank in g['seats']:
            observer = 1 - side
            previous = {}
            hist = m.HistoryTracker()
            bases = [b for p in frames[0][0]['observation']['players'] for b in p[1].values()]
            tracker = m.BeliefTracker(observer, bases)
            for t, frame in enumerate(frames[:-1]):
                pl = frame[0]['observation']['players']
                obs = dict(player=observer, step=t, players=pl,
                           carbon=frame[observer]['observation']['carbon'], trees={})
                bel, known = tracker.update(obs)
                if t % 10 != 5:
                    hist.update(pl, observer)
                else:
                    mine, theirs, opp = m.encode_root_pair(obs, bel, known, hist, m.DEFAULT_CFG)
                    ids, rows = extract(pl, side, 299-t, previous)
                    if ids:
                        _, _, mv, _ = m._root_logits(obs, opp, mine, theirs)
                        pred = head.contact_head(np.array(rows, dtype=np.float32))
                        target = frames[t+1][side]['action'] or {}
                        for wid, lt in zip(ids, pred):
                            pos, cargo, kind = pl[side][2][wid]
                            group = 'planter' if kind == 'PLANTER' else 'empty' if cargo == 0 else 'loaded'
                            yield group, rank, mv[:,pos], lt, m.ACT_TO_IDX[target.get(wid)]
                previous = {k:w[0] for k,w in pl[side][2].items()}


def metrics(rows):
    _, _, main, head, truth = zip(*rows)
    result = dict(n=len(rows))
    for mix in (0., .25, .5, .75, 1.):
        raw = np.stack(main)*(1-mix)+np.stack(head)*mix
        logp = raw - np.logaddexp.reduce(raw, axis=1, keepdims=True)
        result[str(mix)] = dict(acc=float(np.mean(raw.argmax(axis=1) == np.array(truth))),
                                nll=float(-logp[np.arange(len(truth)),list(truth)].mean()))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('root', type=Path)
    p.add_argument('work', type=Path)
    a = p.parse_args()
    groups = defaultdict(list)
    for row in samples(a.source, a.root, a.work):
        groups['all'].append(row)
        groups[row[0]].append(row)
        if row[1] <= 3:
            groups['top3'].append(row)
    data = {name: metrics(items) for name, items in groups.items()}
    (a.work/'predictions.json').write_text(json.dumps(data, indent=2))
    print(data)

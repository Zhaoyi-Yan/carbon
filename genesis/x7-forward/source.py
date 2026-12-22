"""One grouping per map, fixed before forecasting. Only the split builder sees full initial layouts."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT = Path(__file__).resolve().parent
GEN = ROOT.parent
OUT = ROOT/'evidence'
sys.path.insert(0, str(GEN/'x7-economy'))
from cases import Book, pairs, playlog, FORK, game_inputs, read, sha, write, records
from audit import branches
from economy import visible, predict2
from features7 import K, load
from forecast import D, fleet, H
from panel import save


def output(name, data):
    file = OUT / name
    if file.exists() or '--verify' in sys.argv:
        assert file.read_text() == data, name
    else:
        file.write_text(data)


def csvout(name, rows):
    s = io.StringIO()
    w = csv.DictWriter(s, list(rows[0]), lineterminator='\n')
    w.writeheader()
    for r in rows:
        w.writerow({k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v for k,v in r.items()})
    output(name+'.csv', s.getvalue())


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def full_layout(carbon):
    a = np.asarray(carbon, dtype='<f8').reshape(15,15)
    assert a.max() > 0 and np.isfinite(a).all()
    return min(hashlib.sha256(np.rot90(z,k).tobytes()).hexdigest()
               for z in (a, a[:,::-1]) for k in range(4))


def layout(job):
    meta, folder = job
    if meta['split'] == 'local':
        cells = Book(meta['seed']).s[0].observation.full_carbon
    else:
        f = folder/meta['source']
        assert sha(f) == meta['sha']
        cells = json.loads(gzip.decompress(f.read_bytes()))['steps'][0][0]['observation']['full_carbon']
    return full_layout(cells)


def allocate(games, jobs):
    seeds = sorted({m['seed'] for m, *_ in jobs})
    with ProcessPoolExecutor(4) as pool:
        codes = list(pool.map(layout, [(m, x if m['split'] != 'local' else None)
                                       for m,x in games], chunksize=8))
    banned = set(seeds)
    layouts = {full_layout(Book(s).s[0].observation.full_carbon) for s in seeds}
    # Group transitively even if public and local RNGs map the same seed to different layouts.
    groups = {}
    for (m,_), code in zip(games,codes):
        nodes = {code, str(m['seed'])}
        for n in list(nodes):
            nodes.update(groups.get(n, ()))
        for n in nodes:
            groups[n] = nodes
    split = []
    for (m,_), code in zip(games,codes):
        unit = groups[code]
        key = digest('forward-v1|'+'|'.join(sorted(unit)))
        r = int(key[:12],16) / 16**12
        part = 'train' if r < .70 else 'validation' if r < .85 else 'test'
        if unit.intersection(layouts) or unit.intersection(map(str, banned)):
            part = 'excluded'
        split.append(dict(**m,layout=code,group=key,part=part))
    for k in ['seed','layout','group']:
        assert len({(m[k],m['part']) for m in split}) == len({m[k] for m in split})
    return split


def inputs(paths):
    g = list(game_inputs(*map(Path, paths)))
    assert len(g) == 707
    return g


def open_game(job):
    m, x = job
    b = playlog(m['seed'], x) if m['split']=='local' else Book.public(m,x)
    assert len(b.frames)==m['turns']+1
    return b


def view(b,t,i):
    # Inputs to a policy at t, restricted also for local referee states.
    tiles = [0.]*225
    for q in visible(b.frames[t][i]):
        tiles[q] = b.maps[t][i][q]
    return dict(step=t,player=i,players=b.frames[t],carbon=tiles,trees=b.paid[t])


def rows_for_forks():
    raw = {k:list(records(v)) for k,v in FORK.items()}
    for m,prefix,_,_ in pairs():
        arms = branches(raw[m['panel']],m)
        if min(map(len,arms))>=20:
            assert m['t']+20<=299
            yield m,prefix,[[line[:2] for line in a[:20]] for a in arms]


def manifest():
    return dict(protocol='forward-v1', frozen_policy=K,
        scripts={k:sha(ROOT/k) for k in ('source.py','predict.py','run.py','score.py')},
        prior_protocol=sha(GEN/'x7-economy/evidence/design.json'),
        frozen_crossing=sha(GEN/'x7-lanes/crossing.py'),
        forks={k:sha(v) for k,v in FORK.items()}, split=sha(OUT/'split.json'),
        observations='one seat masked up to t; fork inputs include only candidate own first orders',
        gate_windows='train games only, up to 3 points per match, starting 30,115,200 + deterministic jitter 0..49',
        trajectories='8 D4 views, equal weight, 6 simultaneous steps, both seats choose again, same opponent first reply',
        capability='team difference in actual receipts over t+7..t+11 traced only to cargo on board at t+6',
        action='190 paired roots. Pick alternative if strictly higher score. Final realized gap at +20, ties keep original.',
        checks=['replay mean absolute error of predicted transport margin < persistence of current 5-step estimate',
                'adding predicted t+6 bank to predicted t+6 cash produces positive mean paired gain over cash only at +20',
                'more decisions improved than harmed on that same comparison'],
        reporting='no hyperparameter tuning. map bootstrap intervals and leave-one-source-out are secondary',
        if_pass='MPS multitask pilot, train only on train maps, validation early stopping, test final once; no deployment')

"""Extract two-sided features from masked replay observations and future labels separately."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np

HERE = Path(__file__).resolve().parent
ORBIT = '16c89c5bae22499b0acd4464c0f96c32eb7426cdbb505a3c850c33ebf3b0bdfd'


def runtime(path):
    source = path.read_bytes()
    if sha256(source).hexdigest() != ORBIT:
        raise ValueError('Need the pinned Orbit single-file strategy')
    m = ModuleType('frozen_orbit')
    exec(compile(source, str(path), 'exec'), m.__dict__)
    exec((HERE/'features.py').read_text(), m.__dict__)
    return m


def init(folder):
    global work, orbit
    work = folder
    orbit = runtime(work/'yan-QQ-Orbit.py')


def targets(steps):
    # Future observations are for targets only. Tree receipts are gross absorption.
    samples = [frame[0]['observation'] for frame in steps]
    score = np.array([o['players'][0][0]-o['players'][1][0] for o in samples])
    lost, income = [0.], [0.]
    for prev, cur in zip(samples,samples[1:]):
        death = tree = 0.
        for k,sign in ((0,1),(1,-1)):
            team = cur['players'][k]
            death += sign * sum(c for wid,(_,c,_) in prev['players'][k][2].items() if wid not in team[2])
            tree += sign * sum(cur['trees'][tid][1] for tid in team[3] if tid in cur['trees'])
        lost.append(lost[-1]+death)
        income.append(income[-1]+tree)
    def delta(arr, length):
        a = np.asarray(arr)
        return a[np.minimum(np.arange(len(a))+length,len(a)-1)] - a
    return np.stack([delta(score, n) for n in (10,30,60,299)] +
                    [delta(lost,10),delta(income,30),np.full(len(score),np.sign(score[-1])),score],axis=1)


def observations(steps, cfg, phase):
    # Alternate the observer independently of winner, while advancing both
    # histories every tick. No future or omniscient map is passed into the tracker.
    first = steps[0][0]['observation']['players']
    bases = [b for p in first for b in p[1].values()]
    trackers = [orbit.BeliefTracker(i,bases) for i in range(2)]
    for t,frame in enumerate(steps[:-1]):
        pl = frame[0]['observation']['players']
        observer = (t+phase) % 2
        for side in (0,1):
            view = dict(step=t,players=pl,player=side,carbon=frame[side]['observation']['carbon'])
            estimate, visible = trackers[side].update(view)
            if side == observer:
                board = orbit.SimState.from_obs(view, estimate)
                known = visible
        if t:
            yield t, board, known


def extract(row):
    data=(work/'replays'/row['file']).read_bytes()
    assert sha256(data).hexdigest() == row['sha256']
    replay=json.loads(gzip.decompress(data))
    steps, cfg = replay['steps'], replay['configuration']
    assert len(steps)==300 and cfg['episodeSteps']==300 and cfg['size']==15
    y = targets(steps)
    features, econ = [], []
    for t, board, _ in observations(steps,cfg,int(row['id'][-1],16)):
        features.append(orbit._asset_pair(board,cfg))
        econ.append(orbit.heuristic_value_diff(board,0,cfg)-y[t,7])
    path = work/'samples'/f"{row['id']}-{row['game']}.npz"
    np.savez(path,x=np.asarray(features,np.float32),y=y[1:-1].astype(np.float32),
             prior=np.asarray(econ,np.float32))
    return len(features)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    (folder/'samples').mkdir(exist_ok=True)
    manifest=json.loads((HERE/'manifest.json').read_text())
    with ProcessPoolExecutor(max_workers=5,initializer=init,initargs=(folder,)) as pool:
        counts=list(pool.map(extract,manifest))
    assert all(n==298 for n in counts)
    print(len(counts),sum(counts))

"""Compress the warm model's contested collector preferences onto the frozen v10 features."""
import argparse
import collections
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "experiments/v7"), str(ROOT / "experiments/v6")]
from master_full import original, encoded, arrays
from learn_policy import Features

BASE_SHA = '11bd5b59d440bc41a201a55ca1b803328665440fd1ff3215d36f505ab78560b5'
WARM_SHA = '5b6a522df5e62029bc0db0b0238ba776ccedd5ab7ff6910636da34596ae1b507'
DIST = np.array([[min(abs(p//15-q//15),15-abs(p//15-q//15))+min(abs(p%15-q%15),15-abs(p%15-q%15))
                  for q in range(225)] for p in range(225)])


def contexts(g, row):
    seat = row['seat']
    rng = np.random.default_rng(int(row['layout'][:12], 16) + seat)
    steps = [0] + [int(rng.choice(group)) for group in np.array_split(np.arange(1,299),63)]
    indices, positions = [], []
    for i,t in enumerate(steps):
        board = g['steps'][t][0]['observation']['players']
        targets = [p for p,v,role in board[1-seat][2].values() if role=='COLLECTOR' and v>=100]
        if not targets:
            continue
        for p,v,role in board[seat][2].values():
            if role=='COLLECTOR' and v<=32 and DIST[p,targets].min()<=3:
                indices.append(i)
                positions.append(p)
    return np.array(indices, dtype=int), np.array(positions, dtype=int)


def extract(rows, games, cache, work, net, features, device):
    x, targets, truth, styles = [], [], [], []
    for row in rows:
        game=games[row['id'],row['game']]
        raw=(cache/game['file']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==game['sha256']
        indices, pos=contexts(json.loads(gzip.decompress(raw)),row)
        if not len(pos):
            continue
        frames, inv=np.unique(indices,return_inverse=True)
        with np.load(work/(row['stem']+'.npz')) as z:
            boards=z['x'][frames]
            ids=np.full(len(frames),20,dtype=np.int64)
            hidden=features(boards,ids)[inv,pos]
            logits,_=net(torch.from_numpy(boards).to(device).float()*.01,torch.from_numpy(ids).to(device),
                         torch.from_numpy(z['s'][frames]).to(device))
            target=logits.cpu().numpy()[inv,pos,:5]
            x.extend(hidden)
            targets.extend(target-target.mean(1,keepdims=True))
            truth.extend(z['a'][indices,0,pos])
            styles.extend([row['style']]*len(pos))
    h=np.asarray(x,dtype=float)
    return np.c_[h,np.ones(len(h))],np.array(targets),np.array(truth),np.array(styles)


def score(logits, labels):
    lp=logits-logits.max(1,keepdims=True)
    return {'accuracy':float(np.mean(logits.argmax(1)==labels)),
            'nll':float(np.mean(np.log(np.exp(lp).sum(1))-lp[np.arange(len(labels)),labels]))}


def main(cache, work):
    torch.set_num_threads(1)
    dev='mps' if torch.backends.mps.is_available() else 'cpu'
    base=work/'v10.py'
    warm=HERE.parent/'warm-v10/submission.py'
    assert hashlib.sha256(base.read_bytes()).hexdigest()==BASE_SHA
    assert hashlib.sha256(warm.read_bytes()).hexdigest()==WARM_SHA
    w=arrays(encoded(base))
    old=np.vstack([w['hw.w'].reshape(5,-1).T,w['hw.b']]).astype(float)
    old-=old.mean(1,keepdims=True)
    features=Features(w,dev)
    net=original(warm).to(dev).eval()
    rows=json.loads((HERE.parent/'splits.json').read_text())
    source=json.loads((HERE.parent/'sources.json').read_text())
    games={(r['id'],r['game']):r for r in source['games']}
    scorecard={}
    for split in ('train','valid','test'):
        with torch.inference_mode():
            h,y,label,style=extract([r for r in rows if r['fold']==split],games,cache,work,net,features,dev)
        if split=='train':
            # Equal mass per teacher. Shrink the fitted directional correction towards v10.
            counts=np.bincount(style,minlength=5)
            sw=np.sqrt(len(h)/(5*counts[style]))[:,None]
            design=h*sw
            gram=design.T@design
            penalty=np.diag(np.maximum(1e-3,.015*np.diag(gram)))
            delta=np.linalg.solve(gram+penalty,design.T@((y-h@old)*sw))
            coefs=old+delta
            np.savez(HERE/'hunter-head.npz',coefs=coefs.astype(np.float32))
        z=h@coefs
        scorecard[split]=dict(n=len(h),by_teacher=np.bincount(style,minlength=5).tolist(),
                              v10=score(h@old,label),warm=score(y,label),head=score(z,label),
                              agreement_with_warm=float(np.mean(z.argmax(1)==y.argmax(1))))
    (HERE/'hunter-fit.json').write_text(json.dumps(scorecard,indent=2)+'\n')
    print(scorecard['test'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('work',type=Path)
    a=p.parse_args();main(a.cache,a.work)

"""Distil close-contact moves, holding out entire replay IDs before extraction."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from types import ModuleType
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def features():
    m = ModuleType('features')
    m.NB4 = tuple(((p-15)%225, p//15*15+(p+1)%15, (p+15)%225, p//15*15+(p-1)%15)
                  for p in range(225))
    m.move_pos = lambda p,a: m.NB4[p][a-1] if a else p
    def loop(x,y):
        return min(abs(x-y), 15-abs(x-y))
    m.RING_DIST = [[loop(p//15,q//15)+loop(p%15,q%15) for q in range(225)] for p in range(225)]
    exec((HERE/'contest.py').read_text(), m.__dict__)
    return m.contest_features


def examples(root, work):
    ranks = {r['id']: r['board_rank'] for r in json.loads((HERE/'board.json').read_text())}
    extract = features()
    X, y, rank, folds = [], [], [], []
    manifest = []
    moves = [None, 'UP', 'RIGHT', 'DOWN', 'LEFT']
    for g in json.loads((root/'index.json').read_text()):
        if g['steps'] != 299 or set(g['statuses'].values()) != {'DONE'}:
            continue
        # Keep both seats of a match together, including old two-game matches.
        fold = int(hashlib.sha256(g['id'].encode()).hexdigest(), 16) % 5
        selected = [(i, ranks.get(g['strategies'][slot]['id'], 1000))
                    for i, slot in enumerate(g['order'])]
        selected = [(i, r) for i, r in selected if r <= 20]
        if not selected:
            continue
        manifest.append(dict(id=g['id'], game=g['game'], seats=selected, fold=fold))
        frames = json.loads(gzip.decompress((root/g['file']).read_bytes()))['steps']
        for i, r in selected:
            previous = {}
            for t, frame in enumerate(frames[:-1]):
                players = frame[0]['observation']['players']
                ids, rows = extract(players, i, 299 - t, previous)
                previous = {k: w[0] for k, w in players[i][2].items()}
                action = frames[t+1][i]['action'] or {}
                if ids:
                    X.append(np.array(rows, dtype=np.float32))
                    y.extend(moves.index(action.get(wid)) for wid in ids)
                    rank.extend([r]*len(ids))
                    folds.extend([fold]*len(ids))
    (work/'manifest.json').write_text(json.dumps(manifest))
    np.savez(work/'features.npz', X=np.concatenate(X), y=y, rank=rank, fold=folds)


def train(work):
    torch.set_num_threads(1)
    torch.manual_seed(119)
    raw = np.load(work/'features.npz')
    x, y, r, f = [torch.from_numpy(raw[k]) for k in ('X','y','rank','fold')]
    model = nn.Sequential(nn.Linear(x.shape[2], 48), nn.SiLU(), nn.Linear(48, 24),
                          nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    idx = torch.where(f != 0)[0]
    valid = f == 0
    for epoch in range(12):
        if epoch == 9:
            opt.param_groups[0]['lr'] = .001
        for ids in idx[torch.randperm(len(idx))].split(1024):
            loss = nn.functional.cross_entropy(model(x[ids]).squeeze(-1), y[ids], reduction='none')
            weight = 1. / torch.sqrt(r[ids].float().clamp_min(2))
            opt.zero_grad()
            (loss * weight).mean().backward()
            opt.step()
    with torch.no_grad():
        model.eval()
        stats = {'train_examples':len(idx), 'validation_examples':int(valid.sum())}
        for k, ids in [('validation',valid), ('top3',valid & (r<=3))]:
            pred = model(x[ids]).squeeze(-1)
            stats[k] = {'accuracy':float((pred.argmax(-1)==y[ids]).float().mean()),
                        'nll':float(nn.functional.cross_entropy(pred,y[ids]))}
        print(stats)
        (work/'fit.json').write_text(json.dumps(stats,indent=2))
        np.savez(work/'head.npz', *(param.numpy() for param in model.parameters()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('work',type=Path)
    args = p.parse_args()
    examples(args.root, args.work)
    train(args.work)

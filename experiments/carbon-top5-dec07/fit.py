"""Fit an enemy move predictor from official public games. Split by initial board."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tactics import _ct_rows, _CT_ACTIONS, _CT_DIST
from grove import _gr_features

TEACHER = '03d6bbec62009e6a3ad78b36502b42df'
ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)
torch.manual_seed(701)
parser = argparse.ArgumentParser()
parser.add_argument('index', type=Path)
parser.add_argument('archive', type=Path)
parser.add_argument('--planters', action='store_true')
args = parser.parse_args()
if args.planters:
    TEACHER = '5e24d4049654afd1ece9726ed7044d36'
groups = []
for row in json.loads(args.index.read_text()):
    if TEACHER not in [s['id'] for s in row['strategies'].values()] or set(row['statuses'].values()) != {'DONE'}:
        continue
    seat = next(i for i, ab in enumerate(row['order']) if row['strategies'][ab]['id'] == TEACHER)
    with gzip.open(args.archive / row['file']) as stream:
        replay = json.load(stream)
    steps = replay['steps']
    first = steps[0][0]['observation']
    layout = [first['full_carbon'], [sorted(p[1].values()) for p in first['players']]]
    signature = hashlib.sha256(json.dumps(layout, separators=(',', ':')).encode()).hexdigest()
    X, y, close = [], [], []
    previous = None
    for before, after in zip(steps, steps[1:]):
        obs = before[0]['observation']
        players = obs['players']
        if args.planters:
            keys, features = _gr_features(players,seat,obs['step'],before[seat]['observation']['carbon'],previous)
        else:
            keys, features = _ct_rows(players, seat, obs['step'], previous)
        previous = players
        if not keys:
            continue
        actions = after[seat]['action'] or {}
        ep = [w[0] for w in players[1-seat][2].values()]
        p = [players[seat][2][k][0] for k in keys]
        contested = (_CT_DIST[p][:, ep].min(1) <= 2) if ep else np.zeros(len(p), dtype=bool)
        X.append(features)
        y.extend(_CT_ACTIONS.index(actions.get(k, 'NONE')) for k in keys)
        close.extend(contested)
    if X:
        groups.append((row['id'], signature, np.concatenate(X), np.asarray(y), np.asarray(close)))
layouts = sorted({g[1] for g in groups})
held = set(layouts[::5])
def tensors(test):
    subset = [g for g in groups if (g[1] in held) == test]
    return [torch.from_numpy(np.concatenate([g[i] for g in subset])) for i in (2, 3, 4)]
X, y, close = tensors(False)
T, ty, tc = tensors(True)
net = nn.Sequential(nn.Linear(X.shape[-1], 48), nn.ReLU(), nn.Linear(48, 1))
opt = torch.optim.AdamW(net.parameters(), lr=.003)
for epoch in range(32):
    for batch in torch.randperm(len(y)).split(512):
        logits = net(X[batch]).squeeze(-1)
        objective = nn.functional.cross_entropy(logits, y[batch], reduction='none')
        loss = (objective * (1 + close[batch])).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    logits = net(T).squeeze(-1)
    correct = logits.argmax(1) == ty
    stats = {'train_actions':len(y), 'test_actions':len(ty),'training_layouts':len(layouts)-len(held),
             'held_layouts':len(held),'test_accuracy':float(correct.float().mean()),
             'test_contested_n':int(tc.sum()),'test_contested_accuracy':float(correct[tc].float().mean()),
             'test_contested_majority':float(ty[tc].bincount().max()/tc.sum()),
             'test_contested_nll':float(nn.functional.cross_entropy(logits[tc],ty[tc])),
             'teacher':TEACHER,'games':[{'id':g[0], 'layout':g[1], 'split':'test' if g[1] in held else 'train'} for g in groups]}
weights = {name: value.detach().numpy().round(7).tolist() for name,value in
           zip(('W1','B1','W2','B2'),(net[0].weight.T,net[0].bias,net[2].weight.T,net[2].bias))}
(ROOT/('grove-weights.json' if args.planters else 'weights.json')).write_text(json.dumps(weights,separators=(',', ':'))+'\n')
(ROOT/'results'/('planter-predictor.json' if args.planters else 'predictor.json')).write_text(json.dumps(stats,indent=2)+'\n')
print({k:v for k,v in stats.items() if k != 'games'})

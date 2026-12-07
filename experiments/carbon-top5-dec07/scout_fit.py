"""Predict RyanX hunter moves and subsequent steals from legal current features."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import tactics as module

here=Path(__file__).resolve().parent
for f in ('field.py','scout.py'):
    exec(compile((here/f).read_bytes(),f,'exec'), vars(module))
p=argparse.ArgumentParser()
p.add_argument('index',type=Path)
p.add_argument('archive',type=Path)
a=p.parse_args()
teacher=json.loads((here/'results/predictor.json').read_text())
splits={r['id']:r['split'] for r in teacher['games']}
data=defaultdict(list)
torch.manual_seed(38921)
torch.set_num_threads(2)
for row in json.loads(a.index.read_text()):
    if row['id'] not in splits:continue
    with gzip.open(a.archive/row['file']) as f:frames=json.load(f)['steps']
    side=next(i for i,b in enumerate(row['order']) if row['strategies'][b]['id']==teacher['teacher'])
    future=defaultdict(set)
    for j,(before,after) in enumerate(zip(frames,frames[1:])):
        players=before[0]['observation']['players']
        pl,foe=players[side],players[1-side]
        acts=[frame['action'] or {} for frame in after]
        enemy_arrivals=defaultdict(float)
        for k,(pos,cargo,role) in foe[2].items():
            if role=='COLLECTOR' and cargo>=60:
                dst=int(module._CT_STEP[pos,module._CT_ACTIONS.index(acts[1-side].get(k,'NONE'))])
                enemy_arrivals[dst]+=cargo
        for k,(pos,cargo,role) in pl[2].items():
            following=after[0]['observation']['players'][side][2].get(k)
            if role!='COLLECTOR' or cargo>35 or following is None:continue
            if enemy_arrivals.get(following[0],0)>=60:
                future[k].add(j)
    prev=None
    for j,(before,after) in enumerate(zip(frames,frames[1:])):
        players=before[0]['observation']['players']
        own,opp=players[side],players[1-side]
        keys,X=module._scout_rows(players,side,j,prev)
        prev=players
        prey=[v[0] for v in opp[2].values() if v[2]=='COLLECTOR' and v[1]>=25]
        if not keys or not prey:continue
        action=after[side]['action'] or {}
        keep=[i for i,k in enumerate(keys) if own[2][k][1]<=35 and module._CT_DIST[own[2][k][0],prey].min()<=8]
        if not keep:continue
        labels=[module._CT_ACTIONS.index(action.get(keys[i],'NONE')) for i in keep]
        value=[min((n for n in range(8) if j+n in future[keys[i]]),default=8) for i in keep]
        data[splits[row['id']]].append((X[keep],np.array(labels),np.array(value)))
def load(group):
    return [torch.from_numpy(np.concatenate([row[i] for row in data[group]])) for i in (0,1,2)]
X,y,h=load('train')
V,vy,vh=load('test')
net=nn.Sequential(nn.Linear(X.shape[-1],64),nn.ReLU(),nn.Linear(64,2))
opt=torch.optim.AdamW(net.parameters(),lr=.0025)
for epoch in range(32):
    for batch in torch.randperm(len(y)).split(512):
        a=net(X[batch])
        move=nn.functional.cross_entropy(a[:,:,0],y[batch],reduction='none')
        success=nn.functional.binary_cross_entropy_with_logits(a[torch.arange(len(batch)),y[batch],1],(h[batch]<8).float(),reduction='none')
        loss=(move*(1+3*(h[batch]<8))+2*success).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    pred=net(V)
    pos=vh<8
    prob=pred[torch.arange(len(vy)),vy,1].sigmoid()
    hi=prob>=prob.quantile(.8)
    stats={'train_n':len(y),'train_future_receipt':int((h<8).sum()),'test_n':len(vy),'test_future_receipt':int(pos.sum()),
           'test_accuracy':float((pred[:,:,0].argmax(1)==vy).float().mean()),
           'test_positive_accuracy':float((pred[pos,:,0].argmax(1)==vy[pos]).float().mean()),
           'test_future_receipt_rate':float(pos.float().mean()),'test_high_quintile_receipt_rate':float(pos[hi].float().mean())}
weights={k:w.detach().numpy().round(7).tolist() for k,w in zip(('W1','B1','W2','B2'),(net[0].weight.T,net[0].bias,net[2].weight.T,net[2].bias))}
(here/'scout-weights.json').write_text(json.dumps(weights,separators=(',',':'))+'\n')
(here/'results'/'scout-predictor.json').write_text(json.dumps(stats,indent=2)+'\n')
print(stats)

"""Fit a carrier-motion ranker on both sides, with entire layouts held out."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import tactics as t

here=Path(__file__).resolve().parent
exec(compile((here/'field.py').read_bytes(),'field.py','exec'),vars(t))
p=argparse.ArgumentParser()
p.add_argument('index',type=Path)
p.add_argument('archive',type=Path)
args=p.parse_args()
torch.set_num_threads(2)
torch.manual_seed(7642)
groups=[]
for row in json.loads(args.index.read_text()):
    with gzip.open(args.archive/row['file']) as f:
        frames=json.load(f)['steps']
    initial=frames[0][0]['observation']
    layout=[initial['full_carbon'],[sorted(p[1].values()) for p in initial['players']]]
    key=hashlib.sha256(json.dumps(layout,separators=(',',':')).encode()).hexdigest()
    xs,ys,masks=[],[],[]
    previous=None
    for before,after in zip(frames,frames[1:]):
        obs=before[0]['observation']
        for side in (0,1):
            keys,X=t._af_rows(obs['players'],side,obs['step'],previous)
            rivals=list(obs['players'][1-side][2].values())
            if not keys or not rivals:continue
            units=obs['players'][side][2]
            near=t._CT_DIST[[units[k][0] for k in keys]][:,[w[0] for w in rivals]].min(1)
            use=near<=4
            if not use.any():continue
            acts=after[side]['action'] or {}
            xs.append(X[use])
            ys.extend(t._CT_ACTIONS.index(acts.get(k,'NONE')) for k,m in zip(keys,use) if m)
            masks.extend(int(units[k][1]>=60 and close<=2) for k,close,m in zip(keys,near,use) if m)
        previous=obs['players']
    if xs:groups.append((row['id'],key,np.concatenate(xs),np.array(ys),np.array(masks,dtype=bool)))
ordered=sorted({row[1] for row in groups})
hold=set(ordered[::5])
def dataset(test):
    picked=[r for r in groups if (r[1] in hold)==test]
    return [torch.from_numpy(np.concatenate([r[i] for r in picked])) for i in (2,3,4)]
X,y,special=dataset(False)
V,vy,vs=dataset(True)
net=nn.Sequential(nn.Linear(X.size(-1),64),nn.ReLU(),nn.Linear(64,1))
opt=torch.optim.AdamW(net.parameters(),lr=.0025)
for e in range(30):
    for batch in torch.randperm(len(y)).split(768):
        pred=net(X[batch]).squeeze(-1)
        loss=(nn.functional.cross_entropy(pred,y[batch],reduction='none')*(1+2.5*special[batch])).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    prob=net(V).squeeze(-1)
    metrics={'train_examples':len(y),'held_examples':len(vy),'held_exposed_loads':int(vs.sum()),
             'held_exposed_accuracy':float((prob[vs].argmax(1)==vy[vs]).float().mean()),
             'held_exposed_nll':float(nn.functional.cross_entropy(prob[vs],vy[vs])),
             'held_layouts':sorted(hold),'games':len(groups),'train_layouts':len(ordered)-len(hold)}
weights={k:x.detach().numpy().round(7).tolist() for k,x in zip(('W1','B1','W2','B2'),(net[0].weight.T,net[0].bias,net[2].weight.T,net[2].bias))}
(here/'field-weights.json').write_text(json.dumps(weights,separators=(',',':'))+'\n')
(here/'results'/'field-predictor.json').write_text(json.dumps(metrics,indent=2)+'\n')
print({k:v for k,v in metrics.items() if k!='held_layouts'})

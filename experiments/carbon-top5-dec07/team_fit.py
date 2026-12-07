"""Transfer the frozen 32-channel team CNN to current RyanX-V6 public play."""
import argparse
import base64
import copy
import gzip
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root))
sys.path.insert(0,str(root/'experiments/v5'))
sys.path.insert(0,str(root/'experiments/v6r'))
from benchmark import load_strategy
from distill import Student
from train import symmetries

p=argparse.ArgumentParser()
p.add_argument('index',type=Path)
p.add_argument('archive',type=Path)
p.add_argument('baseline',type=Path)
args=p.parse_args()
assert hashlib.sha256(args.baseline.read_bytes()).hexdigest()=='83bc00ca52ba42ece876830649c9bc488105e763179b62018558f555bb94fa9c'
torch.set_num_threads(1)
torch.manual_seed(7621)
rng=np.random.default_rng(7621)
m=load_strategy('replay_encoder',args.baseline)
teacher=json.loads((here/'results/predictor.json').read_text())
folds={r['id']:r['split'] for r in teacher['games']}
val={r['id'] for r in sorted(teacher['games'],key=lambda r:r['layout']) if r['split']=='train'}
val=set(sorted(val)[::6])
data={k:([],[],[]) for k in ('train','valid','test')}
for r in json.loads(args.index.read_text()):
    if r['id'] not in folds:continue
    subset='valid' if r['id'] in val else folds[r['id']]
    X,Y,B=data[subset]
    with gzip.open(args.archive/r['file']) as f:g=json.load(f)
    me=next(i for i,a in enumerate(r['order']) if r['strategies'][a]['id']==teacher['teacher'])
    tracker=m.BeliefTracker(m._Bel,me)
    previous=None
    m._ST.clear()
    for before,after in zip(g['steps'],g['steps'][1:]):
        obs=dict(before[0]['observation'],player=me,carbon=before[me]['observation']['carbon'])
        # The public referee field is explicitly removed before calling the encoder.
        obs.pop('full_carbon',None)
        players,step=obs['players'],obs['step']
        est,known=tracker.step(players,step,obs['carbon'])
        est,known=m._sense_tree_carbon(tracker.bel,obs,g['configuration'],previous,est,known)
        x=m.encode(players,step,me,est,known,previous)
        X.append(np.clip(np.rint(x*100),0,255).astype(np.uint8))
        acts=after[me]['action'] or {}
        y=np.full(225,-1,dtype=np.int8)
        b=y.copy()
        own=players[me]
        for key,(pos,_,_) in own[2].items():y[pos]=m.WIDX.get(acts.get(key),0)
        if own[0]>=g['configuration']['recCollectorCost'] and len(own[2])<g['configuration']['workerLimit']:
            for key,pos in own[1].items():b[pos]=m.BIDX.get(acts.get(key),0)
        Y.append(y)
        B.append(b)
        tracker.set_actions(players,acts)
        previous=players
data={key:tuple(torch.from_numpy(np.stack(l)) for l in parts) for key,parts in data.items()}
st=m._V6R_BYTES
with np.load(io.BytesIO(base64.b64decode(st)),allow_pickle=False) as z: raw=dict(z)
net=Student(width=len(raw['stem.b']),blocks=int(raw['meta'][0]))
def assign(layer,key):
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(raw[key+'.w'].astype(np.float32)))
        layer.bias.copy_(torch.from_numpy(raw[key+'.b'].astype(np.float32)))
assign(net.stem,'stem')
assign(net.workers,'hw')
assign(net.bases,'hb')
for i,layers in enumerate(net.res):
    for layer,name in zip(layers,('c1','g','c2')):assign(layer,f'b{i}.{name}')
net.style=nn.Embedding.from_pretrained(torch.from_numpy(raw['emb'][[20]].astype(np.float32)),freeze=False)
device='mps' if torch.backends.mps.is_available() else 'cpu'
net=net.to(device)
prior=copy.deepcopy(net).eval()
maps=symmetries()
def actor(net,x):
    def wrap(v):
        row=torch.cat((v[:,:,:,-1:],v,v[:,:,:,:1]),dim=3)
        return torch.cat((row[:,:,-1:,:],row,row[:,:,:1,:]),dim=2).contiguous()
    z=(net.stem(wrap(x))+net.style.weight[0][None,:,None,None]).relu()
    for first,gate,second in net.res:
        q=first(wrap(z)).relu()
        q=q+gate(q.mean((2,3)))[:,:,None,None]
        z=(z+second(wrap(q))).relu()
    return net.workers(z).flatten(2), net.bases(z).flatten(2)
def batch(rows,ids,aug):
    x,y,b=[t[ids] for t in rows]
    if aug:
        loc,planes,actions=maps[int(rng.integers(8))]
        x=x.flatten(2)[:,planes][:,:,loc].reshape(x.shape)
        y=actions[y[:,loc].long()]
        b=b[:,loc]
    return x.to(device,dtype=torch.float32)*.01,y.to(device,dtype=torch.long),b.to(device,dtype=torch.long)
def evaluate(model,group):
    totals=np.zeros(6)
    with torch.no_grad():
        for ids in torch.arange(len(data[group][0])).split(64):
            x,y,b=batch(data[group],ids,False)
            for j,(logits,target) in enumerate(zip(actor(model,x),(y,b))):
                mask=target!=-1
                totals[j*3]+=float(mask.sum())
                totals[j*3+1]+=float(((logits.argmax(1)==target)&mask).sum())
                totals[j*3+2]+=float(F.cross_entropy(logits,target,ignore_index=-1,reduction='sum'))
    return {'worker_accuracy':totals[1]/totals[0],'worker_nll':totals[2]/totals[0],
            'base_accuracy':totals[4]/totals[3],'base_nll':totals[5]/totals[3]}
before=evaluate(net,'test')
opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.002)
best=float('inf')
checkpoint=None
history=[]
for epoch in range(8):
    for ids in torch.randperm(len(data['train'][0])).split(48):
        x,y,b=batch(data['train'],ids,True)
        logits=actor(net,x)
        with torch.no_grad(): reference=actor(prior,x)
        loss=0.
        for action,target,base,weight in zip(logits,(y,b),reference,(1.,.55)):
            mask=target!=-1
            norm=mask.sum().clamp(min=1)
            nll=F.cross_entropy(action,target,ignore_index=-1,reduction='sum')/norm
            kl=F.kl_div(action.log_softmax(1),base.softmax(1),reduction='none').sum(1)
            loss+=weight*(nll+.10*(kl*mask).sum()/norm)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
    valid=evaluate(net,'valid')
    history.append(valid)
    metric=valid['worker_nll']+.4*valid['base_nll']
    if metric<best:
        best=metric
        checkpoint={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
net.load_state_dict(checkpoint)
final=evaluate(net,'test')
net=net.cpu()
def export(layer,key,dst):
    dst[key+'.w']=layer.weight.detach().numpy().astype(np.float16)
    dst[key+'.b']=layer.bias.detach().numpy().astype(np.float16)
w={'emb':net.style.weight.detach().numpy().astype(np.float16),'meta':np.array([len(net.res)]),'snames':np.array(['RyanX-V6'])}
for layer,key in [(net.stem,'stem'),(net.workers,'hw'),(net.bases,'hb')]:export(layer,key,w)
for i,layers in enumerate(net.res):
    for layer,name in zip(layers,('c1','g','c2')):export(layer,f'b{i}.{name}',w)
np.savez_compressed(here/'team-weights.npz',**w)
stats={'teacher':teacher['teacher'],'validation_game_ids':sorted(val),'frames':{k:len(v[0]) for k,v in data.items()},
       'before':before,'after':final,'validation':history,'device':device}
(here/'results'/'team-transfer.json').write_text(json.dumps(stats,indent=2)+'\n')
print(before,final,stats['frames'],device)

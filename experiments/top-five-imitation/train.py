"""Train a style-conditioned policy from random initialization; freeze ablations before test."""
import argparse,base64,collections,copy,io,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from network import Policy
from policy import NPLANES,ACTIONS,RECRUIT

here=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('cache',type=Path)
a=p.parse_args()
torch.set_num_threads(2)
torch.manual_seed(617)
rng=np.random.default_rng(617)
device='mps' if torch.backends.mps.is_available() else 'cpu'
rows=json.loads((here/'splits.json').read_text())
source=json.loads((here/'sources.json').read_text())
teachers=[r['name'] for r in source['teachers']]
data={}
for fold in ('train','valid','test'):
    parts=collections.defaultdict(list)
    fold_rows=[r for r in rows if r['fold']==fold]
    for i,r in enumerate(fold_rows):
        with np.load(a.cache/'frames'/(r['stem']+'.npz'),allow_pickle=False) as z:
            for k in ('X','Y','D','H'):
                if fold!='train' or k in ('X','Y'): parts[k].append(z[k])
            n=len(z['X'])
        parts['S'].append(np.full(n,r['style'],np.int64))
        parts['G'].append(np.full(n,i,np.int32))
    data[fold]={k:torch.from_numpy(np.concatenate(v)) for k,v in parts.items()}
    data[fold]['rows']=fold_rows
maps=[]
shape=np.arange(225).reshape(15,15)
for flip in (False,True):
    for rot in range(4):
        def transform(m):return np.rot90(np.fliplr(m) if flip else m,rot)
        loc=transform(shape).ravel().copy()
        around=np.array([112,97,113,127,111])
        new=np.array([np.flatnonzero(loc==q)[0] for q in around])
        dirs=np.array([list(around).index(q) for q in new])
        planes=np.arange(NPLANES)
        for off in (18,36): planes[off+dirs]=off+np.arange(5)
        maps.append((loc,planes,np.r_[dirs,-1]))
def batch(fold,ind,aug=False):
    d=data[fold]
    x,y,s=[d[k][ind] for k in ('X','Y','S')]
    if aug:
        loc,planes,dirs=maps[rng.integers(8)]
        x=x.flatten(2)[:,planes][:,:,loc].reshape(x.shape)
        y=y[:,:,loc].long()
        y[:,:2]=torch.from_numpy(dirs)[y[:,:2]]
    return x.to(device,dtype=torch.float32)*.01,y.to(device,dtype=torch.long),s.to(device)
def parts(z):
    return z[:,:5],z[:,5:10],z[:,10:]
def validation(model):
    hits=np.zeros((5,3))
    count=hits.copy()
    nll=hits.copy()
    with torch.inference_mode():
        for ids in torch.arange(len(data['valid']['S'])).split(96):
            x,y,s=batch('valid',ids)
            for j,logits in enumerate(parts(model(x,s))):
                label=y[:,j]
                loss=F.cross_entropy(logits,label,ignore_index=-1,reduction='none')
                # Accumulate by rows after a single device copy per metric.
                nums=torch.stack([(label>=0).sum(1),((logits.argmax(1)==label)&(label>=0)).sum(1),loss.sum(1)],1).cpu().numpy()
                for st in range(5):
                    ns,h,ce=nums[data['valid']['S'][ids].numpy()==st].sum(0)
                    count[st,j]+=ns;hits[st,j]+=h;nll[st,j]+=ce
    return float(np.average(nll/count,weights=(1.,.85,.65),axis=1).mean())
net=Policy(NPLANES).to(device)
opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.0008)
style_inds=[np.where(data['train']['S'].numpy()==i)[0] for i in range(5)]
best=float('inf'); checkpoint=None;history=[]
for epoch in range(18):
    if epoch in (10,15):
        for pg in opt.param_groups:pg['lr']*=.42
    order=np.concatenate([rng.choice(indices,3500,replace=len(indices)<3500) for indices in style_inds])
    rng.shuffle(order)
    net.train()
    for start in range(0,len(order),72):
        ids=order[start:start+72]
        x,y,s=batch('train',ids,True)
        loss=0
        for j,(logits,w) in enumerate(zip(parts(net(x,s)),(1.,.85,.65))):
            target=y[:,j];n=(target>=0).sum().clamp(min=1)
            loss+=w*F.cross_entropy(logits,target,ignore_index=-1,reduction='sum')/n
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.5)
        opt.step()
    score=validation(net.eval());history.append(score)
    if score<best:
        best=score
        checkpoint={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
net.load_state_dict(checkpoint)
weights={k:v.numpy().astype(np.float16) for k,v in checkpoint.items()}
stream=io.BytesIO();np.savez_compressed(stream,**weights)
(here/'weights.npz').write_bytes(stream.getvalue())
# Use the exported precision for validation of mechanisms and for held-out scores.
net.load_state_dict({k:torch.from_numpy(w.astype(np.float32)) for k,w in weights.items()})
net.eval()
opening={}
for st in range(5):
    hist=collections.Counter(tuple(r['opening']) for r in rows if r['style']==st and r['fold']=='train')
    moves,n=hist.most_common(1)[0]
    opening[st]=list(moves) if n>=8 and n/sum(hist.values())>=.82 else None

def observed_scores(fold):
    d=data[fold]
    all_scores=[]
    with torch.inference_mode():
        for ids in torch.arange(len(d['S'])).split(80):
            x,_,s=batch(fold,ids)
            all_scores.append(net(x,s).cpu().numpy().astype(np.float16))
    return np.concatenate(all_scores)
def rule_records(fold,scores):
    d=data[fold];result=[]
    for gi,r in enumerate(d['rows']):
        idx=np.flatnonzero(d['G'].numpy()==gi)
        output=scores[idx].astype(np.float32)
        labels=d['Y'][idx].numpy()
        act=np.stack([output[:,start:end].argmax(1) for start,end in ((0,5),(5,10),(10,13))],axis=1)
        def entry(teacher,raw,alt):
            return [int(len(teacher)),int((raw==teacher).sum()),int((alt==teacher).sum()),int((raw!=alt).sum())]
        local={}
        for k,channel in (('deadline','D'),('ambush','H')):
            tags=d[channel][idx].numpy()
            time,pos=np.nonzero(tags)
            allowed=(tags[time,pos,None] & (1<<np.arange(5)))!=0
            new=np.where(allowed,output[time,:5,pos],-1e8).argmax(1)
            local[k]=entry(labels[time,0,pos],act[time,0,pos],new)
        bases=r['bases'];book=opening[r['style']]
        orig=act[0,2,bases].tolist()
        local['opening']=[int(book is not None),int(orig==r['opening'] and book is not None),
                          int(book==r['opening']),int(book is not None and book!=orig)]
        acc=[]
        for j in range(3):
            mask=labels[:,j]>=0
            acc.append([int(mask.sum()),int((act[:,j][mask]==labels[:,j][mask]).sum()),int((labels[:,j][mask]==0).sum())])
        result.append(dict(id=r['id'],seat=r['seat'],style=r['style'],layout=r['layout'],accuracy=acc,rules=local))
    return result
valid=rule_records('valid',observed_scores('valid'))
enabled=[]
for st in range(5):
    opts=[]
    for rule in ('opening','deadline','ambush'):
        items=[r for r in valid if r['style']==st]
        per_map=collections.Counter()
        for r in items:
            n,old,new,changes=r['rules'][rule]
            per_map[r['layout']]+=new-old
        n,old,new,changes=np.sum([r['rules'][rule] for r in items],axis=0)
        opts.append(bool(n>=(5 if rule=='opening' else 20) and new>old and changes>=2 and
                         (new-old)/max(1,n)>=.02 and sum(v>0 for v in per_map.values())>sum(v<0 for v in per_map.values())))
    enabled.append([opening[st] if opts[0] else None,opts[1],opts[2]])
test=rule_records('test',observed_scores('test'))
report={'teachers':teachers,'epochs':len(history),'best_epoch':int(np.argmin(history))+1,'validation_nll':history,
        'opening_train_candidates':[opening[i] for i in range(5)],'selected_on_validation':enabled,
        'deployment_teacher':teachers[0],'validation':valid,'test':test}
(here/'evaluation.json').write_text(json.dumps(report,indent=1,ensure_ascii=False)+'\n')
sourcecode=(here/'policy.py').read_text()
sourcecode+='\n_STYLE=0\n_ALLOW_JOINT=[False]*5\n_RULES='+repr(enabled)+'\n'
sourcecode+="_blob=base64.b64decode("+repr(base64.b64encode(stream.getvalue()).decode())+")\n"
sourcecode+="with np.load(io.BytesIO(_blob), allow_pickle=False) as _archive:\n    _WEIGHTS={k:_archive[k].astype(np.float32) for k in _archive.files}\ndel _blob\n"
compile(sourcecode,'submission.py','exec')
(here/'submission.py').write_text(sourcecode)
print('Finished',len(rows),'teacher games/seats. Enabled:',enabled,'best epoch',report['best_epoch'])

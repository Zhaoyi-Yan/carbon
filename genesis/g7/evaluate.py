"""Validate the shipped CPU computation on masked histories, no policy rollouts."""
from common7 import *
import gzip
import numpy as np
from opponent import _G7Memory,_g7infer
import torch
from train7 import Model,SCALE


def params(folder):
    with np.load(folder/'gru.npz') as z:
        return [v.astype('f') for v in z.values()]


def metric(logits,y,mask):
    y=y[mask]
    z=logits[mask].astype(float)
    loss=np.logaddexp.reduce(z,axis=-1)-z[np.arange(len(y)),y]
    hit=z.argmax(-1)==y
    return dict(n=len(y),accuracy=round(float(hit.mean()),7),nll=round(float(loss.mean()),7))


def replay(folder,row,weights,compare):
    i=row['index']
    game=json.loads(gzip.decompress((folder/f'{i}.json.gz').read_bytes()))
    with np.load(folder/f'{i}.npz') as z:
        logs,y=z['logits'],z['label']
    observer=_G7Memory()
    pred=np.zeros_like(logs)
    reset=np.zeros_like(logs)
    fresh=np.zeros_like(logs)
    frames=[]
    heavy=np.zeros(y.shape,bool)
    contact=heavy.copy()
    for t,(players,carbon,known) in enumerate(game):
        s=row['seat']
        n=len(players[s][2])
        f,x,links=observer.features(players,s,t,carbon,known,logs[t,:n])
        delta,h=_g7infer(weights,f,x,links,observer.h)
        zero=np.zeros_like(observer.h)
        cold,_=_g7infer(weights,f,x,links,zero)
        if compare:
            fv=np.zeros((10,5,f.shape[-1]),np.float32)
            fv[:n]=f
            frames.append((fv,x,np.eye(12,dtype=np.float32)[links,:11]))
        observer.h[:11]=h
        pred[t,:n]=SCALE*logs[t,:n]+delta
        reset[t,:n]=SCALE*logs[t,:n]+cold
        # Remove both GRU memory and explicit UID history to measure all adaptation.
        f0,x0,l0=_G7Memory().features(players,s,t,carbon,known,logs[t,:n])
        fresh[t,:n]=SCALE*logs[t,:n]+_g7infer(weights,f0,x0,l0,zero)[0]
        heavy[t,:n]=x[:n,1]>=.7
        contact[t,:n]=f[:,:,16:18].any((1,2))
    error=0.
    if compare:
        m=Model(frames[0][0].shape[-1])
        for w,v in zip(m.parameters(),[weights[0],weights[2],weights[1],*weights[3:]]):
            w.data.copy_(torch.from_numpy(v))
        with torch.no_grad():
            args=[torch.tensor(np.stack(a)[None]) for a in zip(*frames)]
            ref=m(*args,torch.tensor(logs[None])).numpy()[0]
        error=float(np.abs((pred-ref)[y>=0]).max())
        assert error<.0001,error
    return (logs,reset,fresh,pred,y,heavy,contact),error


def assess(folder,split,weights,rows,beta=None):
    selected=[r for r in rows if r['split']==split]
    examples=[]
    for j,r in enumerate(selected):
        a,d=replay(folder,r,weights,j==0)
        if not j:
            parity=d
        examples.append(a)
    base,cold,fresh,model,y,heavy,contact=map(np.stack,zip(*examples))
    live=y>=0
    if beta is None:
        assert split=='valid'
        beta=min([i/100 for i in range(30,151)],key=lambda b:metric(base*b,y,live)['nll'])
    cases=dict(all=live,top10=live&np.array([r['source']=='top10' for r in selected])[:,None,None],
               G6=live&np.array([r['source']=='G6' for r in selected])[:,None,None],
               loaded=live&heavy,contact=live&contact,late=live&(np.arange(299)[None,:,None]>=250))
    variants=dict(raw=base,calibrated=base*beta,no_history=fresh,zero_gru=cold,G7=model)
    by_group={name:{k:metric(v,y,mask) for k,v in variants.items()} for name,mask in cases.items()}
    by_map={}
    for k in sorted({r['layout'] for r in selected}):
        mask=live&np.array([r['layout']==k for r in selected])[:,None,None]
        by_map[k]={a:metric(z,y,mask) for a,z in variants.items()}
    return dict(seats=len(selected),maps=len(by_map),beta=beta,max_error=parity,groups=by_group,layouts=by_map)


def evaluate(folder):
    training=json.loads((folder/'training.json').read_bytes())
    assert training['manifest']==digest(folder/'manifest.json') and training['weights']==digest(folder/'gru.npz')
    weights=params(folder)
    rows=json.loads((folder/'manifest.json').read_bytes())
    valid=assess(folder,'valid',weights,rows)
    write(folder/'valid.json',valid)
    print('valid',valid['groups']['all'])
    assert valid['groups']['all']['G7']['nll']<valid['groups']['all']['calibrated']['nll']
    test=assess(folder,'test',weights,rows,valid['beta'])
    write(folder/'prediction.json',dict(weights=training['weights'],manifest=training['manifest'],valid=valid,test=test))
    print('test',test['groups']['all'])


if __name__=='__main__':
    evaluate(Path(sys.argv[1]))

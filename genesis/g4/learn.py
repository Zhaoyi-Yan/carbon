"""Fit the new planning network using expert, masked, map-disjoint trajectories."""
from pathlib import Path
import json
import math
import sys
import time
from common import history, runtime
from model import GlobalNet
from data import rows, read, targets, view_at
from train import batch, dataset, score
from policy import MOVES, HIRES, np, torch
import torch.nn.functional as F


def features(v,folder,out,split):
    games=list(rows(split))
    n=299*sum(bool(r) for row in games for r in row['ranks'])
    def alloc(k,dtype,*shape):
        return np.lib.format.open_memmap(out/f'{split}-{k}.npy',mode='w+',dtype=dtype,shape=(n,*shape))
    x,y,value=alloc('x','float16',56,15,15),alloc('y','int8',2,15,15),alloc('v','float32',3)
    j=0
    for row in games:
        frames,cfg=read(folder,row)
        for side,rank in enumerate(row['ranks']):
            if not rank:
                continue
            tracker,hist=history(v,frames[0][0]['observation']['players'],side)
            value[j:j+299]=targets(frames,side)
            for t,frame in enumerate(frames[:-1]):
                ob=view_at(frame,side,t)
                bel,known=tracker.update(ob)
                x[j]=v.encode_planes(ob,bel,known,hist,cfg)
                acts=frames[t+1][side]['action'] or {}
                _,bases,workers,_=ob['players'][side]
                y[j].fill(-1)
                for uid,(q,_,_) in workers.items():
                    y[j,0].flat[q]=MOVES.index(acts.get(uid,''))
                for uid,q in bases.items():
                    y[j,1].flat[q]=HIRES.index(acts.get(uid,''))
                j+=1
    assert j==n


def train(folder,epochs=12):
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    torch.manual_seed(54127)
    torch.set_num_threads(3)
    rng=np.random.default_rng(54127)
    net=GlobalNet().to(device)
    tr,val=dataset(folder,'train'),dataset(folder,'valid')
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0003)
    size=192
    rate=torch.optim.lr_scheduler.OneCycleLR(opt,.003,epochs=epochs,
                     steps_per_epoch=math.ceil(len(tr[0])/size),pct_start=.12)
    report=dict(device=device,seed=54127,batch_size=size,epochs=epochs,train=len(tr[0]),
                validation=len(val[0]),parameters=sum(p.numel() for p in net.parameters()),valid=[])
    best=math.inf
    for ep in range(epochs):
        start=time.monotonic()
        order=rng.permutation(len(tr[0]))
        net.train()
        for j in range(0,len(order),size):
            x,y,v=batch(tr,order[j:j+size],device,int(rng.integers(4)),rng.random()<.5)
            # Half of the samples approximate the history-free simulated leaves.
            x[::2,36:44]=0
            pi,pred=net(x)
            loss=(F.cross_entropy(pi[:,:5],y[:,0],ignore_index=-1)
                  +.45*F.cross_entropy(pi[:,5:],y[:,1],ignore_index=-1)
                  +.50*F.smooth_l1_loss(pred,v))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            rate.step()
        stats=score(net,val,device,size)
        report['valid'].append(dict(seconds=time.monotonic()-start,**stats))
        metric=stats['worker_ce']+.45*stats['base_ce']+stats['value_mae'][1]*.0003
        if metric<best:
            report['best_epoch']=ep+1
            best=metric
            np.savez(folder/'float.npz',**{k:v.cpu().numpy() for k,v in net.state_dict().items()})
    with np.load(folder/'float.npz') as w:
        net.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
    test=dataset(folder,'test')
    report['test']=score(net,test,device,size)
    report['test']['n']=len(test[0])
    (folder/'training.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['test'])


if __name__=='__main__':
    folder,baseline,out=map(Path,sys.argv[1:])
    teacher=runtime(baseline)
    for split in ('train','valid','test'):
        features(teacher,folder,out,split)
    train(out)

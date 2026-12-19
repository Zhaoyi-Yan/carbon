"""On-policy proposals, shared opponent replies and common continuation seeds."""
import concurrent.futures
import json
import os
from pathlib import Path
import sys
from data import rows, read, view_at
from policy import History, load_net, np, torch
from search import proposals
from simulator import pack, Kernel

TIMES = [15, 37, 65, 98, 130, 160, 190, 215, 241, 260, 278, 289]


def init(folder, out):
    global snapshot, kernel, net
    torch.set_num_threads(1)
    snapshot=folder
    kernel=Kernel(out)
    net=load_net((out/'g1.npz').read_bytes())


def generate(row):
    train=row['split']=='train'
    n,m=(16,8) if train else (64,32)
    steps,cfg=read(snapshot,row)
    result=[]
    for side,rank in enumerate(row['ranks']):
        if not rank:
            continue
        h=History()
        rng=np.random.default_rng(int(row['id'][:8],16)+side)
        ticks=set(TIMES+rng.integers(-4,5,len(TIMES)))
        for t,frame in enumerate(steps[:-1]):
            view=view_at(frame,side,t)
            h.update(view,cfg)
            if t not in ticks:
                continue
            plans,replies,prior,f=proposals(net,h,view,cfg,n,m)
            acts=np.empty((n,m,2,12),np.int8)
            acts[:,:,side]=plans[:,None,:]
            acts[:,:,1-side]=replies[None,:,:]
            seeds=np.tile(rng.integers(0,2**32,m,dtype=np.uint32),n)
            # The full board is only read once all proposed decisions/features are fixed.
            root=pack(view['players'],frame[0]['observation']['full_carbon'],t)
            raw=kernel.forks(root,acts.reshape(-1,2,12),seeds).reshape(n,m,2,4)
            raw*=(1-2*side)
            result.append((f,prior.astype('float32'),raw,t,side,row['layout']))
    return result


def build(folder,out,jobs):
    with concurrent.futures.ProcessPoolExecutor(jobs, initializer=init,initargs=(folder,out)) as pool:
        for split in ('train','valid','test'):
            samples=[s for batch in pool.map(generate,rows(split)) for s in batch]
            keys=('x','prior','outcomes','t','seat','layout')
            d={k:np.stack(v) for k,v in zip(keys,zip(*samples))}
            np.savez(out/f'fork-{split}.npz',**d)
            print(split,d['x'].shape)
            del d,samples


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))

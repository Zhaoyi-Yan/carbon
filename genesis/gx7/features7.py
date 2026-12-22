"""Training examples at worker positions, from one public teacher's actual decisions."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/'gx6'))
from source6 import read, save, sha, YIG, benchmark
from encode6 import frozen_trunk

DATA = HERE.parent/'gx6'/'evidence'
K = read(DATA/'design.json')['opponents']['Tingchao']
AUG = 4


def load(base):
    assert sha(base)==K
    return benchmark.load_strategy('tingchao7', base, source=base.read_bytes())


def start(base):
    global M
    M = load(base)


def extract(task):
    out, src, row, i = task
    f=src/row['file']
    assert sha(f)==row['sha256']
    doc=json.loads(gzip.decompress(f.read_bytes()))
    seq,cfg=doc['steps'],doc['configuration']
    pid=row['ids'].index(YIG)
    tr,prev=M.ExactMapTracker(pid,cfg),None
    x,y=[],[]
    for t,pair in enumerate(seq[:-1]):
        public=pair[0]['observation']
        obs=dict(player=pid,step=t,players=public['players'],trees=public['trees'],
                 carbon=pair[pid]['observation']['carbon'])
        state=M.SimState.from_obs(obs,carbon_override=tr.update(obs).tolist(),prev_obs=prev)
        prev=obs
        orders=seq[t+1][pid]['action'] or {}
        assert set(orders).issubset(set(public['players'][pid][1])|set(public['players'][pid][2]))
        if t==0:
            continue
        workers=[w for w in state.workers if w.owner==pid]
        if not workers:
            continue
        z=M.encode_state_v10(state,pid,known_mask=tr.known,cfg=cfg)
        for a in range(AUG):
            grid=M.d4_forward_grid(z,a)
            pos=M.d4_forward_grid(np.arange(225).reshape(15,15),a).reshape(-1).argsort()
            for w in workers:
                d=M.STR_TO_DIR[orders.get(w.wid)]
                q=int(pos[w.pos])
                assert grid[5 if w.is_collector else 8,q//15,q%15]==1
                assert pos[M.MOVE_TUP[w.pos][d]]==M.MOVE_TUP[q][M.D4_DIR_FWD[a,d]]
                y.append((len(x),q,M.D4_DIR_FWD[a,d],int(not w.is_collector),int(w.cargo>=60),t,i,a))
            x.append(grid)
    path=out/f'game{i}.npz'
    np.savez(path,x=np.asarray(x,dtype=np.float16), y=np.asarray(y,dtype=np.int32))
    return len(y)


def collect(out, src, base):
    import torch
    from torch.nn import functional as F
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and torch.backends.mps.is_available()
    rows=[a for a in read(DATA/'manifest.json') if YIG in a['ids']]
    assert len(rows)==49 and len({r['layout'] for r in rows})==49
    cache=out/'cache'
    cache.mkdir(exist_ok=True)
    save(out/'examples.json',rows)
    t0=time.monotonic()
    with ProcessPoolExecutor(4, initializer=start, initargs=(base,)) as pool:
        sizes=list(pool.map(extract,[(cache,src,r,i) for i,r in enumerate(rows)]))
    t1=time.monotonic()
    m=load(base)
    net=m._NET_MAIN
    trunk=frozen_trunk(net,m)
    wt={k:v.to('mps') for k,v in net._tw.items()}
    def policy(h, x):
        ph=F.conv2d(h,wt['p_head.weight'],wt['p_head.bias'])
        mw,mb=ph[:,:5],ph[:,10:13]
        if net.has_coord:
            dest=m._ally_dest_density_t(x,mw,mb)
            u=F.silu(F.conv2d(m._torus_pad_t(torch.cat([h,dest],dim=1),1),wt['coord_c.weight'],wt['coord_c.bias']))
            mw=mw+F.conv2d(u,wt['coord_d.weight'],wt['coord_d.bias'])[:,:5]
        return mw
    length=sum(sizes)
    # Direction 0 is the current cell, 1..4 are its four neighbors.
    buf=np.lib.format.open_memmap(cache/'features.npy','w+',dtype='f2',shape=(length,5,net.width+52))
    logits=np.empty((length,5),'f4')
    labels=np.empty((length,8),'i4')
    offset=0
    err=0
    moves=np.asarray(m.MOVE_TABLE,dtype=np.int32)
    for i in range(len(rows)):
        with np.load(cache/f'game{i}.npz') as data:
            x,y=data['x'],data['y']
        for j in range(0,len(x),96):
            z=x[j:j+96].astype('f4')
            a=y[(y[:,0]>=j)&(y[:,0]<j+len(z))]
            h=trunk(z)
            xt=torch.as_tensor(z,device='mps')
            pred=policy(h,xt).permute(0,2,3,1).cpu().numpy().reshape(len(z),225,5)
            if i==0 and j==0:
                ref=net.forward(z[:4], need_value=False)[0]
                err=float(np.max(np.abs(ref.transpose(0,2,3,1).reshape(4,225,5)-pred[:4])))
                assert err<.005,err
            h=h.half().permute(0,2,3,1).cpu().numpy().reshape(len(z),225,-1)
            board=z.transpose(0,2,3,1).reshape(len(z),225,-1)
            sl=slice(offset,offset+len(a))
            steps=a[:,0]-j
            k=steps[:,None],moves[a[:,1]]
            buf[sl,:,:net.width]=h[k]
            buf[sl,:,net.width:]=board[k]
            logits[sl]=pred[steps,a[:,1]]
            labels[sl]=a
            offset+=len(a)
        (cache/f'game{i}.npz').unlink()
    assert offset==length and np.isfinite(logits).all()
    buf.flush()
    np.savez(cache/'examples.npz',logits=logits,labels=labels)
    save(out/'encoded.json',dict(source=K,teacher=YIG,examples=sha(out/'examples.json'),samples=length//AUG,
         transforms=AUG,device='mps',max_logit_error=err,frames_seconds=round(t1-t0,1),
         gpu_seconds=round(time.monotonic()-t1,1),script=sha(Path(__file__))))
    print(read(out/'encoded.json'))


if __name__=='__main__':
    collect(*map(Path,sys.argv[1:4]))

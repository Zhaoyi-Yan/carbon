"""Build labelled trips. Identity is used to follow a worker but never enters a feature."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from study import HERE, DIST, NB, SOURCES
import risk

risk.RING_DIST=DIST
risk.NB4=NB
risk.NB8=[[((p//15+dy)%15)*15+(p%15+dx)%15
           for dx in (-1,0,1) for dy in (-1,0,1) if dx or dy] for p in range(225)]
DIRECTION={'UP':0,'RIGHT':1,'DOWN':2,'LEFT':3}


def outcome(frames,t,seat,wid,p,c):
    # Estimate the share of the original load credited to this side before
    # disappearance. At a base, even a collision credits its owner. Later
    # acquisitions must not inflate this label.
    retained=c
    homes=frames[t][0]['observation']['players'][seat][1].values()
    y=[0.]*6
    for n in range(1,min(20,299-t)+1):
        s=frames[t+n]
        act=(s[seat]['action'] or {}).get(wid)
        dest=NB[p][DIRECTION[act]] if act else p
        if dest in homes:
            for i,h in enumerate((5,10,20)):
                if n<=h:
                    y[3+i]=retained/c
            break
        w=s[0]['observation']['players'][seat][2].get(wid)
        if w is None:
            for i,h in enumerate((5,10,20)):
                y[i]=float(n<=h)
            break
        assert w[0]==dest
        p=w[0]
        retained=min(retained,w[1])
    return y


def extract(args):
    m,work=args
    raw=(work/SOURCES[m['src']]/m['file']).read_bytes()
    assert sha256(raw).hexdigest()==m['sha256']
    steps=json.loads(gzip.decompress(raw))['steps']
    X,Y,weights=[],[],[]
    for t in range(1,299):
        pl=steps[t][0]['observation']['players']
        refs,rows=risk._transport_rows(pl,299-t)
        X.extend(rows)
        for i,w,p,c in refs:
            Y.append(outcome(steps,t,i,w,p,c))
            weights.append([c,int(m['ranks'][i]>0),t])
    dest=work/'samples'/f"{m['id']}-{m['game']}.npz"
    np.savez(dest,x=np.asarray(X,np.float32).reshape(-1,32),
             y=np.asarray(Y,np.float32).reshape(-1,6),meta=np.asarray(weights,np.float32).reshape(-1,3))
    return len(Y)


if __name__=='__main__':
    work=Path(sys.argv[1])
    (work/'samples').mkdir(exist_ok=True)
    records=json.loads((HERE/'manifest.json').read_text())
    with ProcessPoolExecutor(5) as pool:
        nums=list(pool.map(extract,[(m,work) for m in records]))
    print(len(nums),sum(nums))

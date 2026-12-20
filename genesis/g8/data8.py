"""All reachable shared cells, including those the carrier never visited."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from common8 import *
from opponent import _G7Memory,_g7infer,_g7prob,_G7STEP,_G7D
from risk import _g8_cases
import numpy as np


def collect(args):
    folder,row=args
    i,s=row['index'],1-row['seat']
    with np.load(ARCH/'gru.npz') as z:
        weights=[a.astype('f') for a in z.values()]
    with np.load(folder/f'{i}.npz') as z:
        logs,y=z['logits'],z['label']
    frames=json.loads(gzip.decompress((folder/f'{i}.json.gz').read_bytes()))
    mem=_G7Memory()
    samples=[]
    for t,(players,carbon,known) in enumerate(frames):
        ws=players[1-s][2]
        l=logs[t,:len(ws)]
        f,x,link=mem.features(players,1-s,t,carbon,known,l)
        delta,h=_g7infer(weights,f,x,link,mem.h)
        mem.h[:11]=h
        raw=dict(zip(ws,_g7prob(l)))
        gru=dict(zip(ws,_g7prob(.72*l+delta)))
        cases=list(_g8_cases(players,s,t,raw,gru,_G7STEP,_G7D))
        # Only now read enemy orders. For each square any capable attacker suffices.
        actual=dict(zip(ws,y[t]))
        for w,a,q,b,paths,features in cases:
            arrived=any(actual[u]==j for u,j,*_ in paths)
            samples.append([i,t,b,int(arrived),*features])
    return np.asarray(samples,dtype=np.float32)


if __name__=='__main__':
    folder,out=map(Path,sys.argv[1:])
    assert digest(folder/'manifest.json')==digest(ARCH/'manifest.json')
    records=json.loads((ARCH/'manifest.json').read_text())
    with ProcessPoolExecutor(6) as pool:
        arrays=list(pool.map(collect,[(folder,r) for r in records]))
    data={k:np.concatenate([a for r,a in zip(records,arrays) if r['split']==k and len(a)])
          for k in SPLITS}
    np.savez(out/'input.npz',**data)
    print({k:(a.shape,int(a[:,3].sum())) for k,a in data.items()})

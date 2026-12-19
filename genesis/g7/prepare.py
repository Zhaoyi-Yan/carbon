"""Assemble short histories with stable UID mappings and a team token."""
import gzip
from concurrent.futures import ProcessPoolExecutor
from common7 import *
from opponent import _G7Memory
import numpy as np


def build(args):
    out,r=args
    i=r['index']
    game=json.loads(gzip.decompress((out/f'{i}.json.gz').read_bytes()))
    cached=np.load(out/f'{i}.npz')
    logits,labels=cached['logits'],cached['label']
    observer=_G7Memory()
    feats=np.zeros((299,10,5,32),np.float16)
    ctx=np.zeros((299,11,22),np.float16)
    slots=np.zeros((299,11),np.int16)
    for t,(p,c,k) in enumerate(game):
        n=len(p[r['seat']][2])
        assert n==(labels[t]>=0).sum()
        f,ctx[t],slots[t]=observer.features(p,r['seat'],t,c,k,logits[t,:n])
        feats[t,:n]=f
    return feats,ctx,slots,logits,labels


if __name__=='__main__':
    folder=Path(sys.argv[1])
    records=json.loads((folder/'manifest.json').read_bytes())
    with ProcessPoolExecutor(5) as pool:
        parts=list(pool.map(build,[(folder,r) for r in records]))
    np.savez(folder/'input.npz',**{k:np.stack(a) for k,a in zip(('f','x','slots','prior','y'),zip(*parts))})
    print(len(records),'histories encoded')

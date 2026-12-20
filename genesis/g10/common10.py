from pathlib import Path
import sys
HERE10=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE10.parent/'g7'))
from common7 import *
import gzip, random
import numpy as np
ARCH=HERE10.parent/'g9'/'evidence'
sys.path.insert(1,str(PRIOR.parent/'online'))
from study import account
G4='3c30a01c041f4ebd1bcb856199f1c0c9b112926128424d236ba2686ac56ddd8d'
TAGS={'G4':['carbon-baseline-genesis-g4','c7f76304c55af528f0f4fc9d846d19ad00cca354'],'G6':[TAG,REV]}
HASH={'G4':G4,'G6':G6,'G8':'0743a5d3ef8a4f2a5b3dcbabeaed652d34f172a257dd673f168835624f8040fb',
      'kailang':'913703805ff3332f203d2ab9752a1b29b4e95928715d160cb525651c2a124943'}
SCALE=np.array([260,450,650,1150,530,330,1],np.float32)
DIMS=(104,56,32,7)
STEPS=(10,30,60)
STAGES=3
def check(paths):
    assert len(paths)==4 and [digest(p) for p in paths]==list(HASH.values())
    for tag,rev in TAGS.values():
        assert subprocess.check_output(['git','rev-parse',tag+'^{}'],text=True,cwd=ROOT).strip()==rev

def layout(obs):
    data=[15,obs['full_carbon'],[sorted(p[1].values()) for p in obs['players']]]
    return hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest()

def labels(cash,bank,tree):
    # Seat-zero cash increments, separate 60-turn ledgers, and final result.
    end=len(cash)-1
    t=np.arange(end)
    def add(a):
        v=np.cumsum(np.r_[0.,a])
        return v[np.minimum(t+60,end)]-v[t]
    return np.stack([cash[np.minimum(t+n,end)]-cash[t] for n in STEPS]+
                    [cash[-1]-cash[t],add(bank),add(tree),np.full(end,np.sign(cash[-1]))],1)

def packed(path,rows):
    path.write_bytes(gzip.compress(''.join(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n' for r in rows).encode(),mtime=0))

def readlog(path):
    return [json.loads(line) for line in gzip.open(path)]

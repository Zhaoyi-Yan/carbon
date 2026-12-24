"""X10 offline files. Only the explicitly pinned public pure policy is an input."""
import ast, hashlib, json, sys, os, random, gzip
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
GEN=HERE.parent
E=HERE/'evidence'
R=Path(os.environ['R']).resolve()
PARENT=R/'ppo373.py'
MODEL='2e1a70891ed26f941645da83902e0d741374579e5606704286ebe70f867a9c0d'
UPSTREAM='https://117.72.210.134/source/d35f909c75cc5bd47e317ff27a75c3c5'
X8='c819025c7d9215613ca018d3951a4f5b382dda9255e17b5bcf14dc325d0e6b27'
K='db2c4be3e40dde04917c12cf69742f65f07afacbf472a487d5d2f7594f044eae'
TAG='carbon-baseline-x8-safe'
REV='ba759b69ea838e38fdb256ad1c5aec068c9ca7c5'
sys.path.insert(1,str(GEN.parent))
import benchmark
benchmark.limit_math_threads()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_bytes())

def save(path,obj):
    raw=json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2,default=lambda x:x.tolist())+'\n'
    if path.exists():assert raw==path.read_text(),path
    else:
        tmp=path.with_suffix('.partial')
        tmp.write_text(raw)
        tmp.replace(path)

def make_parent():
    assert sha(PARENT)==MODEL
    return benchmark.load_strategy('public373net',PARENT)

def unpack(m):
    line=next(s for s in PARENT.read_text().splitlines() if s.startswith('_V6_W = '))
    enc=ast.literal_eval(line.split(' = ',1)[1])
    assert hashlib.sha256(enc.encode()).hexdigest()=='ffa852f5b530de812008f3356e5231a177091389ce70cbc1070b9080ee3d93d9'
    return m._v6rt.decode_weights(enc,'zlib'),line

def layout(grid):
    grid=np.array(grid,dtype='<f8').reshape(15,15)
    return min(hashlib.sha256(np.rot90(v,k).tobytes()).hexdigest() for v in [grid,grid[:,::-1]] for k in range(4))

def plan():
    import subprocess
    assert subprocess.check_output(['git','rev-parse',TAG+'^{}'],cwd=HERE,text=True).strip()==REV
    assert sha(PARENT)==MODEL
    benchmark.configure_engine()
    prior=[]
    for pat in ['*manifest*.json','*schedule*.json','*plan*.json']:
        prior+=list(GEN.glob('*/evidence/'+pat))
    prior=[f for f in prior if HERE not in f.parents]
    for name in ('search-ablation/plan.json','x8-action-audit/panel.json'):
        if (R.parent/name).exists():prior.append(R.parent/name)
    occupied=b' '.join(p.read_bytes() for p in prior)
    pool=random.Random(1024122401).sample(range(100_000_000,2_100_000_000),346)
    rows=[]
    for idx,seed in enumerate(pool):
        state,env=benchmark.new_game(seed,300)
        code=layout(state[0].observation.full_carbon)
        assert code.encode() not in occupied and str(seed).encode() not in occupied
        split='train' if idx<240 else 'validation' if idx<288 else 'test' if idx<336 else 'arena'
        rows.append(dict(index=idx,seed=seed,layout=code,split=split))
    assert len(set(r['layout'] for r in rows))==len(rows)
    spec=dict(parent=MODEL,source=UPSTREAM,baseline=dict(tag=TAG,revision=REV,sha256=X8),tingchao=K,
         maps=rows,protocol='Use self-play only. Select the decoder checkpoint on unseen validation maps. Test and arena are reporting only. Play X8-safe first, then Tingchao and original pure v373. Same first 5 arena layouts vs each, plus 5 more vs pure parent. Both seats. Keep all faults and losses, no substitution. Report official outcomes and complete 299-turn swaps separately.',
         thresholds={'X8-safe':'>=70%','Tingchao':'>=60%','PPO-v373-net':'>50%'},
         rule='Screen only. No automatic adoption or upload. No search, tactical heuristics or new runtime branches.')
    save(E/'plan.json',spec)
if __name__=='__main__':plan()

"""Freeze inputs, independent map groups, and stage decisions before generating any data."""
from pathlib import Path
import os,sys,subprocess,random
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'gx10'))
from core import sha,save,read,benchmark,layout,GEN,R,K,MODEL,PARENT
E=HERE/'evidence'
W=Path(os.getenv('X11_HOME',R.parent/'gx11')).resolve()
TAG='carbon-baseline-x10'
REV='56099839b8930fac69c147106d0a65f321bb3237'
FROZEN='241916f8e039da0620f907898f186792ff9920aa63774ee3347d445dc2c89e33'
X10=R/'yan-QQ-X10.py'
FOES=['X10','PPO-v373-net','Tingchao']
VERSIONS=['N','A','B','C','R']
WEIGHTS={FOES[0]:FROZEN,FOES[1]:MODEL,FOES[2]:K,
  'v257':'b6216515dbf8ce009a0dbc23c9b63f4df31fcab280eda8a156f42a6305f0f0bb',
  'G4':'3c30a01c041f4ebd1bcb856199f1c0c9b112926128424d236ba2686ac56ddd8d',
  'G6':'694c67b227cf9ad027d376eb6778203d8f33f88e4c6e97844ec3a49723bff075'}
FILES={'X10':X10,'PPO-v373-net':PARENT,'Tingchao':R.parent/'gx4/rivals/Tingchao.py',
  'v257':R.parent/'review-1223-pm/v257net.txt','G4':R.parent/'g4/Genesis-G4.py','G6':R.parent/'g6/Genesis-G6.py'}
for key in FILES:FILES[key]=Path(os.getenv('FILE_'+key.replace('-','_'),FILES[key]))
def pin():
    assert subprocess.check_output(['git','rev-parse',TAG+'^{}'],cwd=HERE,text=True).strip()==REV
    assert read(GEN/'gx10/evidence/delivery.json')['sha256']==FROZEN
    assert {k:sha(p) for k,p in FILES.items()}==WEIGHTS
def make():
    pin()
    benchmark.configure_engine()
    W.mkdir(exist_ok=True,parents=True);E.mkdir(exist_ok=True)
    prior=set()
    for pat in ['*plan*.json','*manifest*.json','*schedule*.json']:
        prior.update(p for p in GEN.glob('*/evidence/'+pat) if HERE not in p.parents)
    for rel in ['x8-action-audit/panel.json','search-ablation/plan.json']:
        p=R.parent/rel
        if p.is_file():prior.add(p)
    occupied=b' '.join(p.read_bytes() for p in prior)
    split=['train']*192+['validation']*36+['test']*36+['screen']*9+['confirm']*20
    seeds=random.Random(1124122443).sample(range(10**8,2*10**9),len(split))
    cases=[]
    for j,(part,seed) in enumerate(zip(split,seeds)):
        s,e=benchmark.new_game(seed,300)
        code=layout(s[0].observation.full_carbon)
        assert code.encode() not in occupied and str(seed).encode() not in occupied
        opponent=['X10','v257','G4','G6'][j%4] if j<264 else None
        cases.append(dict(index=j,split=part,seed=seed,layout=code,partner=opponent))
    assert len(set(r['layout'] for r in cases))==len(cases)
    cfg=dict(tag=TAG,commit=REV,inputs=WEIGHTS,maps=cases,script=sha(Path(__file__)),
       variants=dict(N='ordinary continuation',A='long horizon',B='hard root sampling',C='varied opponent',R='random direction, per-tensor size matched to N relative to frozen X10'),
       opponent_mix='four equal groups by layout. Action starts from the same masked history. X10 or v257 pure network, G4 or G6 continuation network with its own historical decoder. No teacher labels.',
       short='3-5 actions early and late, otherwise 5-8',long='20 actions or 50 every fourth root, to end from step 249',
       hard='Pre-action only. Cash pressure with load, outnumbered, threatened return, or tight late score. B mixes half uniform with half hard sampling.',
       fit=dict(epochs=14,batch=192,lr=0.00016,seed=110241,perturb=801143,kl=0.8,drift=0.012,
          selection='minimum common validation loss for equal self and mixed long signals after FP16; test read only after the arena is closed'),
       screen=dict(nmaps=[4,3,2],arms=VERSIONS,also='X10 on matched external maps',
          rule='All swaps complete, score above 50% and mean margin positive vs X10. Total points strictly above both N and R at equal schedules, no execution faults. Half-point per draw. Exploratory screen only.'),
       confirm=dict(nmaps=[10,5,5],rule='Refit the union of all passing A/B/C factors from X10. When only one passes, freeze and verify it alone. If none pass, verify the top single only as exploratory when positive vs X10 in both mean and points. Rank by total points then X10 points then mean margin. Otherwise stop. No new maps after confirmation; no promotion.'),
       procedure='First challenge X10, then each external version. Results read only after the entire stage. No test-time search or additions to upstream inference. Keep every game and fault.')
    save(E/'plan.json',cfg)

if __name__=='__main__':make()

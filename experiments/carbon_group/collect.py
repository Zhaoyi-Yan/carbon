"""Full Carbon games for an offline, exactly enumerable two-decision RL test."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[var]='1'
os.environ['CARBON_DEBUG']='1'
import argparse, base64, hashlib, json, math, re, sys, time
from multiprocessing import Pool
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from benchmark import configure_engine, new_game, observe, validate_actions, load_strategy
configure_engine()
from zerosum_env.envs.carbon import carbon
import numpy as np

SHA='83bc00ca52ba42ece876830649c9bc488105e763179b62018558f555bb94fa9c'
ARM=((20,20),(20,21),(22,20),(22,21))
TURN=120
def key(*args):
    return int.from_bytes(hashlib.sha256(json.dumps(['carbon-stage-20261219-v1',*args]).encode()).digest()[:4],'big')
def init(path):
    global players
    path=Path(path)
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA
    model=re.search(rb"_V6R_BYTES = '([^']+)'",raw).group(1)
    players=[]
    for i in range(2):
        # Skip v9's search warmup and use its own small rollout trunk.
        p=load_strategy('tinyplayer'+str(i),path,raw.rsplit(b'\n_net()\n',1)[0])
        p._SEARCH_OK=False
        p._POLICY=p._Policy(model)
        assert p._POLICY.nb==3
        players.append(p)
def game(job):
    split,idx,seat,arm=job
    seed=key(split,idx,'map')
    streams=[key(split,idx,j,'stream') for j in (0,1)]
    start=time.perf_counter()
    state,env=new_game(seed,300)
    config={k:v for k,v in env.configuration.items() if k!='randomSeed'}
    layout=hashlib.sha256(json.dumps([state[0].observation.players,state[0].observation.full_carbon],sort_keys=True).encode()).hexdigest()
    rival=22 if split=='transfer' else 20
    for i,p in enumerate(players):
        p._SEED=streams[i]
        p._ST.clear()
        p._FC_HISTORY.clear()
    history=hashlib.sha256()
    for turn in range(299):
        for i,p in enumerate(players):
            p._SID=ARM[arm][int(turn>=TURN)] if i==seat else rival
            obs=observe(state,i,turn)
            a=p.agent(obs,config)
            validate_actions(a,obs.players[i])
            state[i].action=a
            if turn<TURN: history.update(json.dumps(a,sort_keys=True).encode())
        carbon.compute_next_board(state,env)
        if any(e.status!='ACTIVE' for e in state):break
    assert all(e.status in ('ACTIVE','DONE') for e in state)
    scores=[e.reward for e in state]
    cash=[t[0] for t in state[0].observation.players]
    d=scores[seat]-scores[1-seat]
    terminal=any(e.status=='DONE' for e in state)
    assert terminal or (turn==298 and cash==scores)
    sign=int(d>0)-int(d<0)
    utility=sign if terminal else .5*sign+.5*math.tanh(d/1500.)
    return dict(split=split,index=idx,seed=seed,seat=seat,layout=layout,arm=arm,sid=ARM[arm],rival=rival,streams=streams,turns=turn+1,
        status=[e.status for e in state],cash=cash,scores=scores,margin=d,utility=utility,prefix=history.hexdigest(),seconds=round(time.perf_counter()-start,5))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frozen')
    parser.add_argument('output')
    parser.add_argument('--jobs',type=int,default=7)
    args=parser.parse_args()
    tasks=[(s,i,y,a) for s,n in [('train',24),('test',16),('transfer',12)] for i in range(n) for y in (0,1) for a in range(4)]
    with open(args.output,'x') as f, Pool(args.jobs,initializer=init,initargs=(args.frozen,)) as pool:
        for i,row in enumerate(pool.imap(game,tasks),1):
            f.write(json.dumps(row)+'\n')
            f.flush()
            if i%16==0:print(i, row['seconds'],flush=True)
if __name__=='__main__':main()

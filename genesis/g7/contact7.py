"""Post-batch diagnosis only. Predict from our view, then label from the completed logs."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from common7 import *
import numpy as np
from zerosum_env.envs.carbon import carbon


def open_policy(path):
    global v
    v=benchmark.load_strategy('g7_forensics',path,source=path.read_bytes())


def analyze(game):
    enemy=int(game['players'][1]['sha256']==G6)
    us=1-enemy
    st,env=benchmark.new_game(game['seed'],300)
    hist=v.HistoryTracker()
    totals=[]
    collisions=[]
    for t,(cmd,cash) in enumerate(game['actions_and_post_cash']):
        obs=benchmark.observe(st,us,t)
        if t==0:
            tracker=v.BeliefTracker(us,[p for a in obs['players'] for p in a[1].values()])
        belief,known=tracker.update(obs)
        x,y,opp=v.encode_root_pair(obs,belief,known,hist,env.configuration)
        logits=v._root_logits(obs,opp,x,y)
        prior=logits[2].copy()
        v._g7_root(obs,belief,known,logits)
        ours=obs['players'][us][2]
        theirs=obs['players'][enemy][2]
        # Evaluation labels become available only after the forecasts above are fixed.
        loaded={w:(q,b,v.move_pos(q,v.ACT_TO_IDX[cmd[us].get(w)]))
                for w,(q,b,k) in ours.items() if b>=70 and k=='COLLECTOR'}
        for i in (0,1):
            st[i].action=cmd[i]
        carbon.compute_next_board(st,env)
        after=st[0].observation.players
        assert [a[0] for a in after]==cash
        for w,(p,b,k) in theirs.items():
            a=v.ACT_TO_IDX[cmd[enemy].get(w)]
            z=v.move_pos(p,a)
            candidates=[u for u,(q,d,_) in loaded.items()
                        if k=='COLLECTOR' and b<=d and v.RING_DIST[q][p]<=2]
            dead=[u for u in candidates if u not in after[us][2] and loaded[u][2]==z]
            probs=[v._g7prob(prior[:,p]),v._G7LIKES[w],v._g7prob(logits[2][:,p])]
            values=[(float(pr.argmax()==a),-float(np.log(max(1e-12,pr[a])))) for pr in probs]
            totals.append([1,int(bool(candidates)),int(bool(dead)),*np.ravel(values)])
            for u in dead:
                collisions.append(dict(step=t,load=loaded[u][1],enemy_load=b,cell=z,
                                       hit=[int(x[0]) for x in values],p=[round(float(pr[a]),5) for pr in probs]))
    return dict(seed=game['seed'],seat=us,collisions=collisions),np.asarray(totals)


def run(folder,path):
    spec=json.loads((folder/'schedule.json').read_text())
    assert digest(path)==spec['candidate']['sha256']
    games=list(map(json.loads,gzip.open(folder/'actions.jsonl.gz')))
    assert len(games)==40 and all(g['turns']==299 and g['status']=='completed' and
        {p['sha256'] for p in g['players']}=={G6,spec['candidate']['sha256']} for g in games)
    with ProcessPoolExecutor(6,initializer=open_policy,initargs=(path,)) as pool:
        items=list(pool.map(analyze,games))
    record=dict(candidate=digest(path),baseline=G6,order=['raw','gru','blend'],
                rows=[r for r,_ in items])
    for seat in (0,1,None):
        z=np.concatenate([a for r,a in items if seat is None or r['seat']==seat])
        stats={}
        for i,k in enumerate(['all','threat','lethal']):
            chosen=z[z[:,i]!=0,3:]
            stats[k]=dict(n=len(chosen),metrics={key:dict(hits=int(chosen[:,j*2].sum()),
                          accuracy=round(float(chosen[:,j*2].mean()),7),
                          nll=round(float(chosen[:,j*2+1].mean()),7))
                          for j,key in enumerate(record['order'])} if len(chosen) else {})
        record['both' if seat is None else str(seat)]=stats
    print(record['both'])
    write(folder/'contacts.json',record)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

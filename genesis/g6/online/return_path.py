"""Replay a real loss and test earlier delivery against fixed recorded orders."""
from study import *
from copy import deepcopy
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import benchmark
benchmark.limit_math_threads()
benchmark.configure_engine()
from zerosum_env.envs.carbon import carbon,idgen

W='player-1-worker-27'
G6='694c67b227cf9ad027d376eb6778203d8f33f88e4c6e97844ec3a49723bff075'


def play(st,env,orders):
    for i,a in enumerate(orders):
        benchmark.validate_actions(a,st[0].observation.players[i])
        st[i].action=a
    carbon.compute_next_board(st,env)


def route(players,team,w):
    p,b,k=players[1][2][w]
    bases=players[1][1]
    dist=lambda q:min(D[q][z] for z in bases.values())
    busy={move(q,team.get(u)) for u,(q,c,k) in players[1][2].items() if u!=w}
    busy.update(q for u,q in bases.items() if u in team)
    alt=[]
    for a in VECTORS:
        q=move(p,a)
        if q in busy or q in players[0][1].values():
            continue
        if any(role=='COLLECTOR' and load<=b and D[q][v]<=1 for v,load,role in players[0][2].values()):
            continue
        if dist(q)<dist(p):
            alt.append((a,q))
    return alt


def trial(st,env,frames,t):
    test=deepcopy(st)
    history=[]
    for h in range(t,min(t+15,299)):
        players=test[0].observation.players
        p,b,k=players[1][2][W]
        team=dict(frames[h+1][1]['action'] or {})
        choices=route(players,team,W)
        if not choices:
            return dict(status='no_safe_progress',history=history)
        a,q=choices[0]
        team[W]=a
        orders=[frames[h+1][0]["action"] or {},team]
        if any(set(cmd)-set(players[i][1])-set(players[i][2]) for i,cmd in enumerate(orders)):
            return dict(status="orders_diverged",history=history)
        play(test,env,orders)
        history.append([h,a,p,q,round(b,3)])
        updated=test[0].observation.players
        if W not in updated[1][2]:
            return dict(status='dead',history=history)
        if q in players[1][1].values():
            assert updated[1][2][W][1]==0
            original=frames[h+1][0]['observation']['players']
            return dict(status='home',amount=round(b,3),arrive=h+1,history=history,
                        margin_change=round(updated[1][0]-updated[0][0]-original[1][0]+original[0][0],2))
    return dict(status='timeout',history=history)


def probe(v,track,hist,ob,cfg):
    # Reproduce G6's pre-beam logits, keeping both decisions blind to enemy orders.
    belief,known=track.update(ob)
    x,y,opp=v.encode_root_pair(ob,belief,known,hist,cfg)
    if ob['step'] not in range(251,271):
        return
    import numpy as np
    mv,rc,emv,erc=v._root_logits(ob,opp,x,y)
    gmv,grc,_=v._G4.forward_batch(np.stack([x,y]))
    board=v.SimState.from_obs(ob,belief)
    pred=v.decode_actions(opp,emv,erc,cfg)
    pos,load,_=ob['players'][1][2][W]
    d=lambda q:min(D[q][b] for b in board.bases[1].values())
    def analyze(scores,hire):
        probs=np.exp(scores[:,pos]-scores[:,pos].max())
        probs=probs/probs.sum()
        plans=v._plans(board,1,scores,hire,pred,cfg,14)
        progress=[a for a in VECTORS if d(move(pos,a))<d(pos)]
        return dict(closer_mass=round(sum(float(probs[v.ACT_TO_IDX[a]]) for a in progress),5),
                    plans=len(plans),closer_plans=sum(cmd.get(W) in progress for cmd,_ in plans),
                    commands=dict(Counter(cmd.get(W,'WAIT') for cmd,_ in plans)))
    return dict(distance=d(pos),cargo=round(load,2),root=analyze(mv,rc),
                blend=analyze(.84*mv+.16*gmv[0],.84*rc+.16*grc[0]))


def run(path,baseline):
    assert digest(baseline)==G6
    obj=json.loads(gzip.decompress(path.read_bytes()))
    frames=obj['steps']
    seed=obj['configuration']['randomSeed']
    st,env=benchmark.new_game(seed,300)
    st[0].observation.full_carbon=frames[0][0]['observation']['full_carbon']
    v=benchmark.load_strategy('frozen_g6_study',baseline,source=baseline.read_bytes())
    track=v.BeliefTracker(1,[q for p in st[0].observation.players for q in p[1].values()])
    hist=v.HistoryTracker()
    rows=[]
    for t in range(299):
        if t<=270:
            diagnostics=probe(v,track,hist,benchmark.observe(st,1,t),env.configuration)
            if diagnostics:
                saved=dict(idgen._id_dict)
                r=trial(st,env,frames,t)
                idgen.reset()
                idgen._id_dict.update(saved)
                r.update(start=t,observed=frames[t+1][1]['action'].get(W,'WAIT'),**diagnostics)
                rows.append(r)
        commands=[p['action'] or {} for p in frames[t+1]]
        play(st,env,commands)
        assert st[0].observation.players==frames[t+1][0]['observation']['players'],t
    return dict(source=digest(path),match=DIRECT,seed=seed,seat=1,worker=W,verified_steps=299,
                baseline=G6,branches=rows)


if __name__=='__main__':
    folder,baseline,out=map(Path,sys.argv[1:])
    r=run(folder/'replays'/(DIRECT+'-1.json.gz'),baseline)
    save(out/'return.json',r)
    for z in r['branches']:
        print(z['start'],z['observed'],z.get('arrive','-'),z.get('amount','-'),
              z['root']['closer_plans'],z['blend']['closer_plans'],z['blend']['closer_mass'])

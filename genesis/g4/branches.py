"""Counterfactual teacher runs. Every continuation order comes from frozen V2.agent."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys

from common import ROOT, BASE, benchmark, runtime, history
from zerosum_env.envs.carbon import carbon, idgen

LOG=ROOT/'experiments/orbit-v2/actions.jsonl.gz'
HORIZON=12


def init(v2_path):
    global v
    v=runtime(v2_path)


def teacher(st,env,tracks):
    actions=[]
    for s in (0,1):
        view=benchmark.observe(st,s,st[0].observation.step)
        v._TRACKER,v._HIST=tracks[s]
        action=v.agent(view,env.configuration)
        benchmark.validate_actions(action,view.players[s])
        actions.append(action)
    return actions


def step(st,env,actions):
    for player,a in zip(st,actions):
        player.action=a
    carbon.compute_next_board(st,env)
    return [p[0] for p in st[0].observation.players]


def observed(v,st,env,seat,pair):
    # This helper is also used to regenerate masked training inputs.
    view=benchmark.observe(st,seat,st[0].observation.step)
    tracker,hist=deepcopy(pair)
    bel,known=tracker.update(view)
    mine,theirs,opp=v.encode_root_pair(view,bel,known,hist,env.configuration)
    board=v.SimState.from_obs(view,bel)
    return view,opp,mine,theirs,board,known


def alternative(v,data,cfg,original,style):
    view,opp,mine,theirs,board,known=data
    s=view.player
    mv,rc,emv,erc=v._root_logits(view,opp,mine,theirs)
    greedy=v.decode_actions(view,mv,rc,cfg)
    predicted=v.decode_actions(opp,emv,erc,cfg)
    plans=v._plans(board,s,mv,rc,predicted,cfg,18)
    if not plans:
        return None
    top=plans[0][1]
    options=[(a,q) for a,q in plans if a!=original and q>=top-9.]
    if greedy!=original and v._valid(board,s,greedy) and style==0:
        return greedy
    if not options:
        return None
    def priority(item):
        a,score=item
        for wid,(pos,c,kind) in board.workers[s].items():
            if a.get(wid)==original.get(wid):
                continue
            if style==1 and kind=='PLANTER':
                score+=4.5
            if style==2 and c>30:
                score+=min(7.,c/30)
        if style==1 and any(a.get(k)!=original.get(k) for k in board.bases[s]):
            score+=3.
        return score
    return max(options,key=priority)[0]


def continuation(st,env,tracks,ids,acts):
    # The interpreter has a process-local entity counter in addition to the board.
    idgen.reset()
    idgen._id_dict.update(ids)
    game=deepcopy(st)
    local=deepcopy(tracks)
    log=[]
    before=dict(v._S_STATS)
    for i in range(HORIZON):
        if i:
            acts=teacher(game,env,local)
        cash=step(game,env,acts)
        log.append([acts,cash])
        if any(p.status!='ACTIVE' for p in game) or game[0].observation.step>=299:
            break
    stats={k:v._S_STATS[k]-before[k] for k in before}
    return dict(steps=log,stats=stats)


def selected_turns(g):
    # Deterministic, independent of future results. One map contributes both seats.
    s=int(g['players'][1]['sha256']==BASE)
    seed=g['seed']
    return [23+seed%51,103+(seed//7)%85,222+(seed//13)%66],s


def generate(task):
    idx,g=task
    turns,side=selected_turns(g)
    assert g['players'][side]['sha256']==BASE
    st,env=benchmark.new_game(g['seed'],300)
    tracks=[history(v,st[0].observation.players,s) for s in (0,1)]
    roots=[]
    for t,(actions,expected) in enumerate(g['actions_and_post_cash']):
        if t in turns:
            ids=dict(idgen._id_dict)
            data=observed(v,st,env,side,tracks[side])
            cloned=deepcopy(tracks)
            common=teacher(st,env,cloned)
            style=(idx+turns.index(t))%3
            alt=alternative(v,data,env.configuration,common[side],style)
            if alt is not None:
                orders=list(common)
                orders[side]=alt
                benchmark.validate_actions(alt,st[0].observation.players[side])
                branches=[continuation(st,env,cloned,ids,a) for a in (common,orders)]
                roots.append(dict(turn=t,style=style,branches=branches))
            idgen.reset()
            idgen._id_dict.update(ids)
        if t==turns[-1]:
            break
        for s,(tracker,hist) in enumerate(tracks):
            tracker.update(benchmark.observe(st,s,t))
            hist.update(st[0].observation.players,s)
        assert step(st,env,actions)==expected
    return dict(seed=g['seed'],seat=side,layout=g['layout_sha256'],attempted=turns,roots=roots)


def save(records,path):
    raw=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in records)
    path.write_bytes(gzip.compress(raw.encode(),mtime=0))


if __name__=='__main__':
    v2,out,jobs=sys.argv[1:]
    games=[json.loads(b) for b in gzip.open(LOG)]
    with ProcessPoolExecutor(int(jobs),initializer=init,initargs=(v2,)) as pool:
        records=list(pool.map(generate,enumerate(games)))
    save(records,Path(out)/'v2-forks.jsonl.gz')
    print(len(records),sum(len(g['roots']) for g in records))

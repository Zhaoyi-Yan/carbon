"""From prior G4 matches, vary a single joint order, then replan on both sides."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
from common6 import PREV, G4, BASE, frozen, benchmark, history, runtime, idgen, json, Path, sys
from branches import step, save, observed


def records():
    games=[json.loads(raw) for d in ('','confirm') for raw in gzip.open(PREV/'evidence'/d/'actions.jsonl.gz')]
    assert len(games)==40 and len({g['layout_sha256'] for g in games})==20
    for g in games:
        assert {p['sha256'] for p in g['players']}=={G4,BASE}
        g['side']=int(g['players'][1]['sha256']==G4)
    return sorted(games,key=lambda r:(r['seed'],r['side']))


def init(current,older):
    global g4,v2
    g4,v2=frozen(current),runtime(older)


def schedule(game):
    # Pair each defeated seat with control cases from winning seats.
    if game['winner']!=game['side']:
        return [22,38,58,102,170,233,279]
    return [27+game['seed']%25 if game['side']==0 else 125+game['seed']%122]


def alternate(data,cfg,original,style):
    view,opp,x,y,board,_=data
    s=view.player
    mv,rc,emv,erc=g4._root_logits(view,opp,x,y)
    guess=g4.decode_actions(opp,emv,erc,cfg)
    plans=g4._plans(board,s,mv,rc,guess,cfg,24)
    if not plans:
        return None
    top=plans[0][1]
    ranked=[]
    for act,score in plans:
        if act==original or score<top-10. or not g4._valid(board,s,act):
            continue
        extra=0.
        for uid,(pos,load,kind) in board.workers[s].items():
            if act.get(uid)==original.get(uid):
                continue
            if style=='forest' and kind=='PLANTER':
                extra+=4.+2.*(uid not in act)
            if style=='return' and load>10:
                dest=g4.move_pos(pos,g4.ACT_TO_IDX[act.get(uid)])
                gain=min(g4.RING_DIST[pos][p] for p in board.bases[s].values())-min(
                    g4.RING_DIST[dest][p] for p in board.bases[s].values())
                extra+=min(5.,load/15.)+2.*gain
        if style=='forest' and any(original.get(b)!=act.get(b) for b in board.bases[s]):
            extra+=2.
        ranked.append((score+extra,act))
    return max(ranked,key=lambda row:row[0])[1] if ranked else None


def resume(st,env,tracks,ids,side,initial):
    state=deepcopy(st)
    memory=deepcopy(tracks)
    idgen.reset()
    idgen._id_dict.update(ids)
    g4._G4_PREV=None
    g4._G4_SKILL.fill(0.)
    # Both branches inherit identical masked history. Clear ephemeral
    # opponent-prediction scores, which are absent in replay files.
    moves=initial
    log=[]
    for depth in range(20):
        if depth:
            moves=[]
            for s in (0,1):
                module=g4 if s==side else v2
                module._TRACKER,module._HIST=memory[s]
                ob=benchmark.observe(state,s,state[0].observation.step)
                cmd=module.agent(ob,env.configuration)
                benchmark.validate_actions(cmd,ob.players[s])
                moves.append(cmd)
        cash=step(state,env,moves)
        log.append([moves,cash])
        if any(p.status!='ACTIVE' for p in state) or state[0].observation.step==299:
            break
    return dict(steps=log)


def reset(game):
    st,env=benchmark.new_game(game['seed'],300)
    if 'initial' in game:
        # Hosted play can use a different random generator from local play.
        st[0].observation.full_carbon=game['initial']
    return st,env


def task(pair):
    game,t=pair
    s=game['side']
    st,env=reset(game)
    tracks=[history(g4,st[0].observation.players,h) for h in (0,1)]
    for k,(actions,cash) in enumerate(game['actions_and_post_cash']):
        if k==t:
            break
        for h,(tracker,hist) in enumerate(tracks):
            tracker.update(benchmark.observe(st,h,k))
            hist.update(st[0].observation.players,h)
        assert step(st,env,actions)==cash
    data=observed(g4,st,env,s,tracks[s])
    style='forest' if t<=60 else 'return'
    other=alternate(data,env.configuration,actions[s],style)
    item=dict(seed=game['seed'],seat=s,layout=game['layout_sha256'],loss=game['winner']!=s,
              turn=t,style=style,branches=[])
    if other is None:
        return item
    benchmark.validate_actions(other,st[0].observation.players[s])
    swapped=list(actions)
    swapped[s]=other
    for h,(tracker,hist) in enumerate(tracks):
        tracker.update(benchmark.observe(st,h,t))
        hist.update(st[0].observation.players,h)
    ids=dict(idgen._id_dict)
    item['branches']=[resume(st,env,tracks,ids,s,a) for a in (actions,swapped)]
    assert item['branches'][0]['steps'][0][1]==cash
    return item


if __name__=='__main__':
    baseline,older,dest=map(Path,sys.argv[1:4])
    jobs=[(g,t) for g in records() for t in schedule(g)]
    if '--smoke' in sys.argv:
        init(baseline,older)
        result=task(next(pair for pair in jobs if pair[1]==279))
        print(result['turn'],[len(r['steps']) for r in result['branches']])
    else:
        with ProcessPoolExecutor(6,initializer=init,initargs=(baseline,older)) as pool:
            rows=list(pool.map(task,jobs))
        save(rows,dest/'forks.jsonl.gz')
        print(len(rows),sum(bool(r['branches']) for r in rows))

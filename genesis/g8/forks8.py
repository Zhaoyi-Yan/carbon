"""Fixed-depth root ablation on pre-action risk sets. No inspection during the run."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import numpy as np
from common8 import *
from zerosum_env.envs.carbon import carbon,idgen


def init(folder):
    global v,spec
    spec=json.loads((folder/'schedule.json').read_bytes())
    src=folder/'Genesis-G8.py'
    assert digest(src)==spec['candidate']['sha256']
    v=benchmark.load_strategy('ablation8',src,source=src.read_bytes())
    # Disable wall clock variation only for the paired diagnostic.
    v._CLOCK=lambda:0.


def advance(st,env,orders):
    for i,a in enumerate(orders):
        benchmark.validate_actions(a,st[0].observation.players[i])
        st[i].action=a
    carbon.compute_next_board(st,env)
    return [p[0] for p in st[0].observation.players]


def selection(game,s):
    # Maximize exposed load within each window. Do not condition on death, cash gain,
    # opponent order or winner. The closest-depot lane scores higher than a detour.
    st,env=benchmark.new_game(game['seed'],300)
    windows=spec['root_intervals']
    best={}
    for t,(orders,expected) in enumerate(game['actions_and_post_cash']):
        players=st[0].observation.players
        i=next((i for i,(l,r) in enumerate(windows) if l<=t<r),None)
        if i is not None:
            homes=players[s][1].values()
            for w,(p,b,k) in players[s][2].items():
                if k!='COLLECTOR' or b<70:
                    continue
                d=min(v.RING_DIST[p][h] for h in homes)
                for q in (p,)+v.NB4[p]:
                    if q in homes or q in players[1-s][1].values():
                        continue
                    if any(role=='COLLECTOR' and cargo<=b and v.RING_DIST[pos][q]<=1
                           for pos,cargo,role in players[1-s][2].values()):
                        priority=b*(1.5 if min(v.RING_DIST[q][h] for h in homes)<d else 1.)
                        if i not in best or priority>best[i][0]:
                            best[i]=(priority,t,w,b)
        assert advance(st,env,orders)==expected
    return {t:(w,b) for _,t,w,b in best.values()}


def continuation(st,env,tracks,orders,s,t):
    state=deepcopy(st)
    memory=deepcopy(tracks)
    # The follow-up uses the same frozen two-symmetry root policy on both sides.
    # No fixed sequence is replayed after the first simultaneous move.
    before=state[0].observation.players
    start=before[s][0]-before[1-s][0]
    results={}
    log=[]
    bank=[0.,0.]
    lost=[0.,0.]
    for depth in range(spec['continuation']):
        before=state[0].observation.players
        if depth:
            views=[]
            planes=[]
            syms=[]
            for j,(tracker,hist) in enumerate(memory):
                obs=benchmark.observe(state,j,t+depth)
                bel,known=tracker.update(obs)
                x=v.encode_planes(obs,bel,known,hist,env.configuration)
                pair=v.canonical_syms(obs,j)[:2]
                syms.extend(pair)
                views.append(obs)
                planes.extend(v.d4_transform_grid(x,r) for r in pair)
            moves,hires,_=v._NET.forward_batch(np.stack(planes))
            z=[v.invert_sym_logits(moves[h],hires[h],sym) for h,sym in enumerate(syms)]
            orders=[v.decode_actions(views[j],*[(z[2*j][l]+z[2*j+1][l])*.5 for l in (0,1)],
                                     env.configuration) for j in (0,1)]
        bases={q:j for j,p in enumerate(before) for q in p[1].values()}
        for j in (0,1):
            for u,(p,b,k) in before[j][2].items():
                q=v.move_pos(p,v.ACT_TO_IDX[orders[j].get(u)])
                if q in bases:
                    bank[bases[q]]+=b
        cash=advance(state,env,orders)
        after=state[0].observation.players
        for j in (0,1):
            lost[j]+=sum(b for u,(_,b,k) in before[j][2].items() if u not in after[j][2])
        log.append([orders,cash])
        if depth in (0,9,19):
            results[str(depth+1)]=dict(margin=round(cash[s]-cash[1-s]-start,3),
                bank=round(bank[s]-bank[1-s],3),lost=round(lost[s],3),enemy_lost=round(lost[1-s],3))
    return dict(steps=log,checkpoints=results)


def choose(s,obs,env,track,mem):
    actions=[]
    trace={}
    for mode in MODES:
        v._G8_RISK=mode in ('risk','both')
        v._G8_ROUTES=mode in ('routes','both')
        v._TRACKER,v._HIST=deepcopy(track)
        v._G7MEM=deepcopy(mem)
        v._G4_PREV=None
        v._G4_SKILL.fill(0.)
        for key in v._G4_TRACE:
            v._G4_TRACE[key]=0
        act=v.agent(obs,env.configuration)
        benchmark.validate_actions(act,obs['players'][s])
        trace[mode]=dict(v._G4_TRACE)
        actions.append(act)
    return actions,trace


def evaluate(game):
    s=int(game['players'][1]['sha256']==G7)
    assert game['players'][s]['sha256']==G7 and game['players'][1-s]['sha256']==G6
    selected=selection(game,s)
    st,env=benchmark.new_game(game['seed'],300)
    bases=[p for side in st[0].observation.players for p in side[1].values()]
    tracks=[(v.BeliefTracker(j,bases),v.HistoryTracker()) for j in range(2)]
    mem=v._G7Memory()
    rows=[]
    for t,(original,cash) in enumerate(game['actions_and_post_cash']):
        if not selected or t>max(selected):
            break
        obs=benchmark.observe(st,s,t)
        if t in selected:
            actions,trace=choose(s,obs,env,tracks[s],mem)
        bel,known=tracks[s][0].update(obs)
        x,y,opp=v.encode_root_pair(obs,bel,known,tracks[s][1],env.configuration)
        # Use just the opponent half of the root for prefix memory.
        syms=v.canonical_syms(opp,1-s)[:2]
        mv,rc,_=v._NET.forward_batch(np.stack([v.d4_transform_grid(y,r) for r in syms]))
        prior=sum(v.invert_sym_logits(mv[h],rc[h],r)[0] for h,r in enumerate(syms))*.5
        v._g7_predict(mem,obs['players'],1-s,t,bel,known,prior,.86)
        tracks[1-s][0].update(benchmark.observe(st,1-s,t))
        tracks[1-s][1].update(obs['players'],1-s)
        if t in selected:
            ids=dict(idgen._id_dict)
            w,b=selected[t]
            row=dict(seed=game['seed'],layout=game['layout_sha256'],seat=s,turn=t,worker=w,
                     cargo=b,trace=trace,branches=[],indices={})
            distinct=[]
            for mode,act in zip(MODES,actions):
                if act not in distinct:
                    distinct.append(act)
                    orders=list(original)
                    orders[s]=act
                    idgen.reset()
                    idgen._id_dict.update(ids)
                    row['branches'].append(continuation(st,env,tracks,orders,s,t))
                row['indices'][mode]=distinct.index(act)
            idgen.reset()
            idgen._id_dict.update(ids)
            rows.append(row)
        assert advance(st,env,original)==cash
    return rows


if __name__=='__main__':
    folder=Path(sys.argv[1])
    games=sorted(map(json.loads,gzip.open(ARCH/'actions.jsonl.gz')),
                 key=lambda r:(r['seed'],r['players'][0]['sha256']))
    assert len(games)==40
    if '--smoke' in sys.argv:
        init(folder)
        print('checked',len(evaluate(games[0])),'forks')
    else:
        with ProcessPoolExecutor(6,initializer=init,initargs=(folder,)) as pool:
            batches=list(pool.map(evaluate,games))
        lines=[json.dumps(r,separators=(',',':'),allow_nan=False) for rows in batches for r in rows]
        (folder/'forks.jsonl.gz').write_bytes(gzip.compress(('\n'.join(lines)+'\n').encode(),mtime=0))

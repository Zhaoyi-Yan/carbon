"""Fixed-depth root ablation on pre-action risk sets. No inspection during the run."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import numpy as np
from common9 import *
from zerosum_env.envs.carbon import carbon,idgen


def init(folder):
    global v,spec
    spec=json.loads((folder/'schedule.json').read_bytes())
    src=folder/'Genesis-G9.py'
    assert digest(src)==spec['candidate']['sha256']
    v=benchmark.load_strategy('ablation9',src,source=src.read_bytes())
    assert spec['fork_source']==digest(ARCH/'actions.jsonl.gz')
    raw=src.read_bytes()
    key=b'_G9_C,_G9_T,_G9_M,_G9_E='
    for mode in MODES[1:]:
        actual=(folder/name(mode)).read_bytes()
        assert digest(folder/name(mode))==spec['variants'][mode]['sha256']
        assert actual==raw.replace(key+repr(flags('combined')).encode(),key+repr(flags(mode)).encode())
    # Disable wall clock variation only for the paired diagnostic.
    v._CLOCK=lambda:0.


def advance(st,env,orders):
    for i,a in enumerate(orders):
        benchmark.validate_actions(a,st[0].observation.players[i])
        st[i].action=a
    carbon.compute_next_board(st,env)
    return [p[0] for p in st[0].observation.players]


def selection(game,s):
    # Pick by pre-action exposure alone, with no outcome or order filter.
    st,env=benchmark.new_game(game['seed'],300)
    windows=spec['root_intervals']
    best={}
    selected={}
    for t,(orders,expected) in enumerate(game['actions_and_post_cash']):
        players=st[0].observation.players
        i=next((i for i,(l,r) in enumerate(windows) if l<=t<r),None)
        loads=[(b,w,p) for w,(p,b,k) in players[s][2].items() if k=='COLLECTOR' and b>0]
        if t in spec['terminal']:
            b,w,p=max(loads,default=(0.,None,None))
            selected[t]=(w,b)
        if i is not None:
            homes=players[s][1].values()
            for b,w,p in loads:
                if b<80:
                    continue
                d=v._g9_dist(p,homes)
                exits=[q for q in v.NB4[p] if v._g9_dist(q,homes)<d]
                covered=sum(q not in homes and any(role=='COLLECTOR' and cargo<=b and v.RING_DIST[pos][q]<=1
                    for pos,cargo,role in players[1-s][2].values()) for q in exits)
                priority=b*(1.+.45*covered+.02*d)
                if i not in best or priority>best[i][0]:
                    best[i]=(priority,t,w,b)
        assert advance(st,env,orders)==expected
    selected.update({t:(w,b) for _,t,w,b in best.values()})
    return selected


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
    horizon=min(spec['continuation'],299-t)
    for depth in range(horizon):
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
        arrived=set()
        for j in (0,1):
            for u,(p,b,k) in before[j][2].items():
                q=v.move_pos(p,v.ACT_TO_IDX[orders[j].get(u)])
                if q in bases:
                    bank[bases[q]]+=b
                    arrived.add(u)
        cash=advance(state,env,orders)
        after=state[0].observation.players
        for j in (0,1):
            lost[j]+=sum(b for u,(_,b,k) in before[j][2].items() if u not in after[j][2] and u not in arrived)
        log.append([orders,cash])
        if depth in (0,9,horizon-1):
            results[str(depth+1)]=dict(margin=round(cash[s]-cash[1-s]-start,3),
                bank=round(bank[s]-bank[1-s],3),lost=round(lost[s],3),enemy_lost=round(lost[1-s],3))
    return dict(steps=log,checkpoints=results)


def toggle(mode):
    v._G9_C,v._G9_T,v._G9_M,v._G9_E=flags(mode)


def choose(s,obs,env,track):
    actions=[]
    trace={}
    for mode in MODES:
        toggle(mode)
        v._TRACKER,v._HIST=deepcopy(track)
        v._G4_PREV=None
        v._G4_SKILL.fill(0.)
        for key in v._G4_TRACE:
            v._G4_TRACE[key]=0
        act=v.agent(obs,env.configuration)
        benchmark.validate_actions(act,obs['players'][s])
        trace[mode]=dict(v._G4_TRACE)
        actions.append(act)
    toggle('G6')
    return actions,trace


def evaluate(game):
    s=int(game['players'][1]['sha256']!=G6)
    assert game['players'][s]['sha256']!=G6 and game['players'][1-s]['sha256']==G6
    selected=selection(game,s)
    st,env=benchmark.new_game(game['seed'],300)
    bases=[p for side in st[0].observation.players for p in side[1].values()]
    tracks=[(v.BeliefTracker(j,bases),v.HistoryTracker()) for j in range(2)]
    rows=[]
    for t,(original,cash) in enumerate(game['actions_and_post_cash']):
        if not selected or t>max(selected):
            break
        obs=benchmark.observe(st,s,t)
        if t in selected:
            actions,trace=choose(s,obs,env,tracks[s])
        for j,(tracker,hist) in enumerate(tracks):
            tracker.update(benchmark.observe(st,j,t))
            hist.update(obs['players'],j)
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
    assert len(games)==40 and all(g['turns']==299 for g in games)
    if '--smoke' in sys.argv:
        init(folder)
        print('checked',len(evaluate(games[0])),'forks')
    else:
        with ProcessPoolExecutor(6,initializer=init,initargs=(folder,)) as pool:
            batches=list(pool.map(evaluate,games))
        lines=[json.dumps(r,separators=(',',':'),allow_nan=False) for rows in batches for r in rows]
        (folder/'forks.jsonl.gz').write_bytes(gzip.compress(('\n'.join(lines)+'\n').encode(),mtime=0))

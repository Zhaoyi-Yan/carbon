"""One pressure case per G6 seat, three route interventions and an untouched control."""
from common12 import *
import statistics as stats

def source():
    games=[g for g in readlog(SOURCE) if any(p['sha256']==G6 for p in g['players'])]
    assert len(games)==40
    return games


def init(base):
    global v
    frozen(base)
    v=diagnostic(base,G6,'route12',ROUTES.read_text())


def shortlist(g,s):
    st,env=benchmark.new_game(g['seed'],300)
    assert layout(st[0].observation)==g['layout_sha256']
    eligible=[]
    for t,(moves,cash) in enumerate(g['actions_and_post_cash']):
        if 85<=t<247:
            pl=st[0].observation.players
            for w,(p,c,k) in pl[s][2].items():
                d=v._d12(p,pl[s][1].values())
                if k!='COLLECTOR' or c<100 or d<6:continue
                threats=[x for x,y,j in pl[1-s][2].values() if j=='COLLECTOR' and y<=c
                         and v.RING_DIST[p][x]<=5]
                if not threats:continue
                near=min(v.RING_DIST[p][x] for x in threats)
                if not any(j=='COLLECTOR' and y<=15 and any(v.RING_DIST[q][x]<=3
                       for x in threats) for q,y,j in pl[s][2].values()):continue
                eligible.append((c+8*d-12*abs(near-2),t,w))
        if t==246:break
        assert advance(st,env,moves)==cash
    return sorted(eligible,reverse=True)[:18]


def decision(st,env,side,t,memory):
    v._TRACKER,v._HIST,v._G4_PREV,skill=memory
    v._G4_SKILL[:]=skill
    cmd=v.agent(benchmark.observe(st,side,t),env.configuration)
    return cmd,(v._TRACKER,v._HIST,v._G4_PREV,v._G4_SKILL.copy())


def select(g):
    s=int(g['players'][1]['sha256']==G6)
    candidates=shortlist(g,s)
    st,env=benchmark.new_game(g['seed'],300)
    bases=[p for team in st[0].observation.players for p in team[1].values()]
    tracks=[(v.BeliefTracker(j,bases),v.HistoryTracker(),None,np.zeros(3)) for j in range(2)]
    accepted=[]
    for t,(moves,cash) in enumerate(g['actions_and_post_cash']):
        if not candidates or t>max(j for _,j,w in candidates):break
        obs=benchmark.observe(st,s,t)
        for score,j,w in candidates:
            if j!=t:continue
            hero,team=decision(st,env,s,t,deepcopy(tracks[s]))
            board=v.SimState.from_obs(obs)
            if not v._valid(board,s,hero):continue
            modes,_=v._choices12(board,s,hero,w)
            if len(modes)!=3 or modes['direct'][0]==modes['clear'][0]:continue
            p,c,k=board.workers[s][w]
            accepted.append((score,t,w,deepcopy(st),deepcopy(tracks),dict(idgen._id_dict),hero,modes,c,
                             v._d12(p,board.bases[s].values())))
        for h,(tr,hist,_,_) in enumerate(tracks):
            tr.update(benchmark.observe(st,h,t))
            hist.update(obs['players'],h)
        assert advance(st,env,moves)==cash
        if accepted and all(j<=t or score<=max(r[0] for r in accepted) for score,j,w in candidates):break
    meta=dict(seed=g['seed'],side=s,layout=g['layout_sha256'],screened=len(candidates))
    if not accepted:return dict(**meta,excluded=True)
    _,t,w,state,tracking,ids,hero,modes,c,d=max(accepted,key=lambda r:r[0])
    orders=[None,None]
    for j in range(2):
        orders[j],tracking[j]=decision(state,env,j,t,tracking[j])
    assert orders[s]==hero
    branches={}
    modes['original']=(hero,(),None)
    for mode in MODES:
        idgen.reset()
        idgen._id_dict.update(ids)
        st=deepcopy(state)
        mem=deepcopy(tracking)
        cmd,path,guard=modes[mode]
        moves=orders.copy()
        moves[s]=cmd
        log=[]
        for step in range(LENGTH):
            if step:
                moves=[]
                for j in range(2):
                    act,mem[j]=decision(st,env,j,t+step,mem[j])
                    moves.append(act)
                if step<PROBE and mode!='original':
                    board=v.SimState.from_obs(benchmark.observe(st,s,t+step))
                    moves[s],path=v._follow12(board,s,moves[s],w,mode,guard,path)
            cash=advance(st,env,moves)
            log.append([moves,cash])
        branches[mode]=log
    return dict(**meta,t=t,worker=w,load=c,distance=d,guard=modes['clear'][2],branches=branches)


def audit(pair):
    g,r=pair
    s=r['side']
    assert r['seed']==g['seed'] and g['layout_sha256']==r['layout'] and g['players'][s]['sha256']==G6
    if r.get('excluded'):return None
    st,env=benchmark.new_game(g['seed'],300)
    t=r['t']
    for moves,cash in g['actions_and_post_cash'][:t]:
        assert advance(st,env,moves)==cash
    pl=st[0].observation.players
    w=r['worker']
    p,c,k=pl[s][2][w]
    assert c==r['load']>=100 and v._d12(p,pl[s][1].values())==r['distance']>=6
    before=pl[s][0]-pl[1-s][0]
    ids=dict(idgen._id_dict)
    root=r['branches']['original'][0][0]
    orders=[r['branches'][mode][0][0][s] for mode in MODES[1:]]
    assert orders[0].get(w)!=orders[1].get(w) and orders[0].get(w)==orders[2].get(w)
    assert orders[0].get(r['guard'])!=orders[2].get(r['guard'])
    board=v.SimState.from_obs(benchmark.observe(st,s,t))
    modes,_=v._choices12(board,s,root[s],w)
    assert [modes[m][0] for m in MODES[1:]]==orders
    out=dict(seed=r['seed'],side=s,t=t,distance=r['distance'],worker=w)
    for mode,log in r['branches'].items():
        state=deepcopy(st)
        idgen.reset()
        idgen._id_dict.update(ids)
        assert len(log)==LENGTH and log[0][0][1-s]==root[1-s]
        bank=np.zeros(2)
        record=dict(paid=0,dead=0)
        for tick,(acts,cash) in enumerate(log,1):
            pre=state[0].observation.players
            bank+=payments(pre,acts,v)
            if not record['paid'] and not record['dead'] and w in pre[s][2]:
                x,y,_=pre[s][2][w]
                if v.move_pos(x,v.ACT_TO_IDX[acts[s].get(w)]) in pre[s][1].values():
                    record['paid']=tick
            assert advance(state,env,acts)==cash
            if not record['paid'] and not record['dead'] and w not in state[0].observation.players[s][2]:
                record['dead']=tick
            if tick in (10,LENGTH):
                record['net'+str(tick)]=diff(bank,s)
                record['margin'+str(tick)]=round(cash[s]-cash[1-s]-before,3)
                record['own'+str(tick)]=round(float(bank[s]),3)
        out[mode]=record
    return out


def summarize(rows):
    used=[r for r in rows if r]
    groups={}
    for mode in MODES:
        group=dict(n=len(used),paid=sum(bool(r[mode]['paid']) for r in used),
            dead=sum(bool(r[mode]['dead']) for r in used))
        for f in ('net10','net20','own20','margin10','margin20'):
            x=[r[mode][f]-r['original'][f] for r in used]
            group[f]=dict(mean=round(stats.mean(x),2),positive=sum(y>0 for y in x),negative=sum(y<0 for y in x))
        groups[mode]=group
    return dict(groups=groups,rows=used,excluded=len(rows)-len(used))


if __name__=='__main__':
    folder,base=map(Path,sys.argv[1:3])
    verify='--verify' in sys.argv
    protocol=dict(source=digest(SOURCE),routes=digest(ROUTES),baseline=G6,
          depth=[3,5],horizon=LENGTH,prefix=PROBE,modes=list(MODES),open_maps=OPEN_SEEDS,formal=FORMAL)
    if verify or '--report' in sys.argv:assert protocol==json.loads((folder/'protocol.json').read_bytes())
    else:write(folder/'protocol.json',protocol)
    games=source()
    with ProcessPoolExecutor(8,initializer=init,initargs=(base,)) as pool:
        if not verify and '--report' not in sys.argv:
            data=list(pool.map(select,games))
            packed(folder/'forks.jsonl.gz',data)
        data=readlog(folder/'forks.jsonl.gz')
        r=summarize(list(pool.map(audit,zip(games,data,strict=True))))
        if verify:assert r==json.loads((folder/'forks.json').read_bytes())
        else:write(folder/'forks.json',r)
        print(json.dumps(r['groups']))

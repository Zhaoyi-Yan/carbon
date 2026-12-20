"""Post-hoc single-map diagnostic only. Never used to build or select G14."""
from forks14 import state,fixed
from common14 import *

START=9
TURN=30
OPTIONS14=('original','skip0','skip1','collector0','collector1')


def deadlock(folder):
    bymap=defaultdict(list)
    for g in readlog(folder/'actions.jsonl.gz'):
        if g['winner'] is None and g['status']=='completed':
            bymap[g['seed']].append(g)
    (games,)=[v for v in bymap.values() if len(v)==4 and any(g['turns']<299 for g in v)]
    return games


def first(game,mode):
    cmds=deepcopy(game['actions_and_post_cash'][START][0])
    seat=int(game['players'][1]['name']=='G14')
    depots=sorted(k for k,a in cmds[seat].items() if a=='RECPLANTER')
    assert len(depots)==2
    if mode!='original':
        uid=depots[int(mode[-1])]
        if mode.startswith('skip'):del cmds[seat][uid]
        else:cmds[seat][uid]='RECCOLLECTOR'
    return cmds,seat


def init_draw(paths):
    global modules
    modules={name:fixed(path,'draw14_'+name) for name,path in paths.items()}


def continuation(job):
    game,mode=job
    moves,seat=first(game,mode)
    agents=[modules[p['name']] for p in game['players']]
    st,env=state(game,START,agents)
    log=[]
    for t in range(START,TURN):
        if t>START:
            moves=[m.agent(benchmark.observe(st,j,t),env.configuration) for j,m in enumerate(agents)]
        else:
            # Update the observation histories even though the first action is imposed.
            for j,m in enumerate(agents):
                ob=benchmark.observe(st,j,t)
                m._TRACKER.update(ob)
                m._HIST.update(ob['players'],j)
        log.append([moves,advance(st,env,moves)])
    return dict(seed=game['seed'],seat=seat,opponent=game['players'][1-seat]['name'],mode=mode,log=log)


def record(games,folder,paths):
    lock(paths)
    spec=json.loads((folder/'schedule.json').read_bytes())
    candidate=folder/'Genesis-G14.py'
    assert digest(candidate)==spec['candidate']['sha256']
    opts=dict(G4=paths[0],G6=paths[1],G14=candidate)
    with ProcessPoolExecutor(5,initializer=init_draw,initargs=(opts,)) as pool:
        packed(folder/'draw.jsonl.gz',list(pool.map(continuation,[(g,m) for g in games for m in OPTIONS14])))


def profile(players,s):
    cash,_,units,trees=players[s]
    cols=[x for x in units.values() if x[2]=='COLLECTOR']
    return dict(cash=cash,workers=len(units),collectors=len(cols),trees=len(trees),
                cargo=round(sum(x[1] for x in cols),2))


def audit_draw(games,folder,base):
    frozen(base)
    v=load_agent(base)
    records=readlog(folder/'draw.jsonl.gz')
    rows=[]
    for (g,m),r in zip([(g,m) for g in games for m in OPTIONS14],records,strict=True):
        moves,s=first(g,m)
        assert r['log'][0][0]==moves and r['seed']==g['seed'] and r['mode']==m
        assert r['seat']==s and r['opponent']==g['players'][1-s]['name']
        assert len(r['log'])==TURN-START
        st,env=state(g,START)
        cfg=env.configuration
        result=dict(seat=s,opponent=r['opponent'],mode=m,start=profile(st[0].observation.players,s))
        bank=[0.,0.]
        for t,(moves,cash) in enumerate(r['log'],START+1):
            b=payments(st[0].observation.players,moves,v)
            for i in (0,1):bank[i]+=b[i]
            assert advance(st,env,moves)==cash
            if t in (10,12,20,30):
                result[str(t)]=dict(**profile(st[0].observation.players,s),margin=diff(cash,s),
                                    bank=round(bank[s],2),net=diff(bank,s))
        rows.append(result)
    summary={}
    for m in OPTIONS14:
        group=[r['30'] for r in rows if r['mode']==m]
        summary[m]={k:round(mean(a[k] for a in group),3) for k in group[0]}
    return dict(seed=games[0]['seed'],start=START,end=TURN,depth=[3,6],post_hoc=True,
                plant=cfg['plantCost'],hire=cfg['recCollectorCost'],summary=summary,rows=rows)


if __name__=='__main__':
    folder,g4,g6=map(Path,sys.argv[1:4])
    games=deadlock(folder)
    if '--verify' not in sys.argv and '--report' not in sys.argv:record(games,folder,[g4,g6])
    outcome=audit_draw(games,folder,g6)
    if '--verify' in sys.argv:assert outcome==json.loads((folder/'draw.json').read_bytes())
    else:write(folder/'draw.json',outcome)
    print('Verified',len(outcome['rows']),'post-hoc openings on one map.')

"""Replay a masked prefix, then let both seats plan afresh at fixed depths."""
from common13 import *
from bundle13 import build
from tempfile import TemporaryDirectory
from statistics import mean
from concurrent.futures import as_completed


def index():
    games={}
    for game in readlog(REF12):
        side=int(game['players'][1]['sha256']==V12)
        assert game['players'][side]['sha256']==V12
        opp=next(n for n in ('G4','G6') if HASH[n]==game['players'][1-side]['sha256'])
        games[game['seed'],side,opp]=game
    assert len(games)==80
    return games


def init(path,sha,g4,g6):
    global hero,opponents,files,games
    files={'G4':g4,'G6':g6}
    opponents={}
    hero=diagnostic(path,sha,'probe13')
    apply=hero._apply13
    def trace(b,s,cmd,pred):
        out=apply(b,s,cmd,pred)
        if cmd!=out:hero.changes.append([b.step,cmd])
        return out
    hero._apply13=trace
    games=index()


def reset(agent,side,bases):
    agent._TRACKER=agent.BeliefTracker(side,bases)
    agent._HIST=agent.HistoryTracker()
    agent._G4_PREV=agent._G12_NEXT=None
    agent._G4_SKILL.fill(0.)
    for k in agent._G4_TRACE:agent._G4_TRACE[k]=0


def state(game,t,agents=None):
    st,env=benchmark.new_game(game['seed'],300)
    assert layout(st[0].observation)==game['layout_sha256']
    if agents:
        homes=[p for pl in st[0].observation.players for p in pl[1].values()]
        for j,m in enumerate(agents):reset(m,j,homes)
    for step,(orders,cash) in enumerate(game['actions_and_post_cash'][:t]):
        if agents:
            for j,m in enumerate(agents):
                obs=benchmark.observe(st,j,step)
                m._TRACKER.update(obs)
                m._HIST.update(obs['players'],j)
        assert advance(st,env,orders)==cash
    return st,env


def play(job):
    key,t,arm,horizon=job
    seed,s,opp=key
    if opp not in opponents:
        opponents[opp]=diagnostic(files[opp],HASH[opp],'rival13'+opp)
    agents=[hero,opponents[opp]][::1-2*s]
    hero._G13_FLAGS=OPTIONS[arm]
    hero.changes=[]
    st,env=state(games[key],t,agents)
    log=[]
    for step in range(t,t+horizon):
        moves=[m.agent(benchmark.observe(st,j,step),env.configuration) for j,m in enumerate(agents)]
        log.append([moves,advance(st,env,moves)])
    return dict(seed=seed,side=s,opponent=opp,t=t,arm=arm,log=log,changes=hero.changes,
                trace={k:hero._G4_TRACE[k] for k in ('stress','reserve','release','light','escape','attack','checked','vetoed') if k in hero._G4_TRACE})


def audit(rows,protocol,base):
    games=index()
    v=benchmark.load_strategy('ledger13',base,source=base.read_bytes())
    result=[]
    for job,row in zip(jobs(protocol),rows,strict=True):
        key,t,arm,horizon=job
        seed,s,opp=key
        assert [seed,s,opp,t,arm,horizon]==[row[k] for k in ('seed','side','opponent','t','arm')]+[len(row['log'])]
        if arm=='original':
            anchor=row
            assert not row['changes']
        # Until the first intervention the underlying policy and opponent must agree.
        for i,(moves,cash) in enumerate(row['log']):
            if row['changes'] and i+t>row['changes'][0][0]:break
            original=anchor['log'][i][0]
            assert moves[1-s]==original[1-s]
            if row['changes'] and i+t==row['changes'][0][0]:
                assert original[s]==row['changes'][0][1]!=moves[s]
            else:assert moves[s]==original[s]
        st,env=state(games[key],t)
        initial=st[0].observation.players
        start=initial[s][0]-initial[1-s][0]
        bank=np.zeros(2)
        first=[horizon+1]*2
        low=[0,0]
        deadload=[0.,0.]
        r=dict(seed=seed,seat=s,opponent=opp,t=t,arm=arm,changes=len(row['changes']))
        for i,(acts,cash) in enumerate(row['log'],1):
            pl=st[0].observation.players
            paid=payments(pl,acts,v)
            bank+=paid
            assert advance(st,env,acts)==cash
            after=st[0].observation.players
            for j in (0,1):
                if paid[j]>0:first[j]=min(i,first[j])
                low[j]+=int(cash[j]<30)
                for w,(p,c,k) in pl[j][2].items():
                    if w not in after[j][2] and c and v.move_pos(p,v.ACT_TO_IDX[acts[j].get(w)]) not in pl[j][1].values():
                        deadload[j]+=c
            if i in (10,20,horizon):
                r['margin'+str(i)]=round(cash[s]-cash[1-s]-start,3)
                r['net'+str(i)]=diff(bank,s)
        r.update(own=round(float(bank[s]),3),enemy=round(float(bank[1-s]),3),
                 delay=first[s],enemy_delay=first[1-s],low=low[s],enemy_low=low[1-s],
                 own_lost=round(deadload[s],3),enemy_lost=round(deadload[1-s],3))
        result.append(r)
    horizon=protocol['horizon']
    report={}
    arms=protocol['arms']
    for i,name in enumerate(arms):
        subset=result[i::len(arms)]
        base_rows=result[::len(arms)]
        diff_cash=[r['margin'+str(horizon)]-b['margin'+str(horizon)] for r,b in zip(subset,base_rows)]
        report[name]=dict(changed=sum(r['changes']>0 for r in subset),
            paid=sum(r['delay']<=horizon for r in subset),pay10=sum(r['delay']<=10 for r in subset),
            better=sum(d>0 for d in diff_cash),worse=sum(d<0 for d in diff_cash),
            mean={k:round(mean(r[k] for r in subset),3) for k in subset[0] if k not in
                  ('seed','seat','opponent','t','arm')})
    return dict(arms=report,rows=result)


def jobs(protocol):
    return [(tuple(key),t,arm,protocol['horizon']) for key,t in protocol['roots'] for arm in protocol['arms']]


def batch(out,paths,prefix,roots,arms,horizon,verify=False):
    g4,g6,base=paths
    lock(paths[:2])
    first=prefix=='crisis'
    target=out/(prefix+'-protocol.json')
    with TemporaryDirectory() as tmp:
        file=Path(tmp)/'strategy.py'
        meta=build(base,file,arms[-1],first,prefix=='guarded')
        protocol=dict(source=digest(REF12),baselines=TAGS,sha=[G4,G6,V12],candidate=meta,
            roots=roots,flags={a:OPTIONS[a] for a in arms},arms=list(arms),horizon=horizon,depth=[3,5])
        protocol=json.loads(json.dumps(protocol))
        if verify or target.exists():assert protocol==json.loads(target.read_bytes())
        else:write(target,protocol)
        path=out/(prefix+'.jsonl.gz')
        if not verify:
            cache=out/'branches'/digest(target)
            cache.mkdir(parents=True,exist_ok=True)
            if prefix=='guarded':
                # Identical CPU-depth controls. Only the two attack arms change.
                prior=readlog(out/'arms.jsonl.gz')
                prev=json.loads((out/'arms-protocol.json').read_bytes())
                assert jobs(prev)==jobs(protocol) and prev['depth']==protocol['depth']
                for i,r in enumerate(prior):
                    if r['arm'] in ('original','defense'):(cache/str(i)).write_text(json.dumps(r))
            with ProcessPoolExecutor(8,initializer=init,initargs=(file,meta['sha256'],g4,g6)) as pool:
                pending={pool.submit(play,job):cache/str(i) for i,job in enumerate(jobs(protocol)) if not (cache/str(i)).exists()}
                for future in as_completed(pending):
                    dst=pending[future]
                    dst.with_suffix('.tmp').write_text(json.dumps(future.result(),allow_nan=False))
                    dst.with_suffix('.tmp').replace(dst)
            packed(path,[json.loads((cache/str(i)).read_bytes()) for i in range(len(jobs(protocol)))])
    r=audit(readlog(path),protocol,base)
    if verify:assert r==json.loads((out/(prefix+'.json')).read_bytes())
    else:write(out/(prefix+'.json'),r)
    print('Verified',len(r['rows']),prefix,'continuations.')


if __name__=='__main__':
    batch(Path(sys.argv[1]),list(map(Path,sys.argv[2:5])),'crisis',
          [((CASE,0,'G4'),t) for t in STARTS],DEF,40,'--verify' in sys.argv)

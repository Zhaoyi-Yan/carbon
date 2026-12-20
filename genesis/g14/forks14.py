"""Fixed-depth matched continuations. Do not inspect outcomes before the complete batch."""
from bundle14 import *
from forks13 import index,state
from concurrent.futures import ProcessPoolExecutor,as_completed
import gc


def select():
    # Search strictly pre-action observations. Rank by exposure, never by
    # the archived command, the resulting score or subsequent survival.
    candidates=defaultdict(list)
    for key,g in index().items():
        seed,s,op=key
        if seed==CASE:continue
        st,env=benchmark.new_game(seed,300)
        best={}
        def dist(p,homes):
            def ring(d):return min(abs(d),15-abs(d))
            return min(ring(p//15-q//15)+ring(p%15-q%15) for q in homes)
        for t,(acts,cash) in enumerate(g['actions_and_post_cash'][:221]):
            if 24<=t<=220:
                pl=st[0].observation.players
                money,bases,units,trees=pl[s]
                home=bases.values()
                away=pl[1-s][1].values()
                cols=[(x,b) for x,b,k in units.values() if k=='COLLECTOR']
                foes=[(x,b) for x,b,k in pl[1-s][2].values() if k=='COLLECTOR']
                risk=sum(b<=15 and dist(x,home)<=2 for x,b in foes)
                mass=sum(b for p,b in cols)
                load=[b for x,b in cols if b>=100 and dist(x,home)>=6]
                attackers=sum(b<=10 and dist(x,away)<=3 for x,b in cols)
                scores={}
                if t<96 and 30<=money<60 and len(units)<10:
                    scores['liquidity']=risk+.004*mass-abs(money-40)/20-.2*len(trees)
                if t>=100 and load:
                    scores['transport']=len(load)+.004*max(load)+.2*risk
                if t>=100 and attackers and sum(b for x,b in foes)>=220:
                    scores['pressure']=attackers+.002*sum(b for x,b in foes)
                if t==110+seed%80:
                    scores['ordinary']=(seed*17+31*s)%7919
                for label,val in scores.items():
                    if label not in best or best[label][0]<val:best[label]=(val,t)
            assert advance(st,env,acts)==cash
        for label,(val,t) in best.items():
            candidates[label,op,s].append((val,key,t))
    used=set()
    roots=[]
    for label in PANEL:
        for op in ('G4','G6'):
            for s in (0,1):
                choices=[x for x in sorted(candidates[label,op,s],reverse=True) if x[1] not in used]
                assert len(choices)>=2
                for value,key,t in choices[:2]:
                    roots.append(dict(group=label,key=list(key),t=t))
                    used.add(key)
    roots.extend(dict(group='crisis',key=[CASE,0,'G4'],t=t) for t in (58,63,66,100))
    return roots


def fixed(path,name):
    src=path.read_text()
    for key,value in (('while depth < min(left, 6)','while depth < min(left, 3)'),
                      ('while depth<min(left,9)','while depth<min(left,6)')):
        src=edit(src,key,value)
    m=benchmark.load_strategy(name,path,source=src.encode())
    m._CLOCK=lambda:0.
    return m


def init(files):
    global source,mods,logs
    source=files
    mods={}
    logs=index()


def module(name,role):
    if role in mods:
        if mods[role][0]==name:return mods[role][1]
        del mods[role]
        sys.modules.pop(role,None)
        gc.collect()
    obj=fixed(source[name],role)
    mods[role]=(name,obj)
    return obj


def play(job):
    root,arm=job
    key=tuple(root['key'])
    seed,s,op=key
    hero=module(arm,'hero14')
    agents=[hero,module(op,'enemy14')][::1-2*s]
    t=root['t']
    st,env=state(logs[key],t,agents)
    steps=[]
    for j in range(t,t+HORIZON):
        acts=[m.agent(benchmark.observe(st,i,j),env.configuration) for i,m in enumerate(agents)]
        steps.append([acts,advance(st,env,acts)])
    return dict(root=root,arm=arm,log=steps,trace=dict(hero._G4_TRACE))


def jobs(spec):
    # Place identical modules together. No feedback into search or root selection.
    return [(root,arm) for arm in ARMS14 for root in spec['roots']]


def run(out,spec,files):
    cache=out/'cache'/digest(out/'protocol.json')
    cache.mkdir(parents=True,exist_ok=True)
    work=jobs(spec)
    with ProcessPoolExecutor(8,initializer=init,initargs=(files,)) as pool:
        tasks={pool.submit(play,j):cache/str(i) for i,j in enumerate(work) if not (cache/str(i)).exists()}
        for f in as_completed(tasks):
            path=tasks[f]
            path.with_suffix('.tmp').write_text(json.dumps(f.result(),allow_nan=False))
            path.with_suffix('.tmp').replace(path)
    rows=[json.loads((cache/str(i)).read_bytes()) for i in range(len(work))]
    packed(out/'forks.jsonl.gz',rows)


def ledger(root,arm,log,st,env,v):
    seed,s,op=root['key']
    before=st[0].observation.players
    initial=before[s][0]-before[1-s][0]
    bank=[0.,0.]
    first=HORIZON+1
    r=dict(**root,arm=arm)
    assert len(log)==HORIZON
    for i,(moves,cash) in enumerate(log,1):
        paid=payments(st[0].observation.players,moves,v)
        if paid[s]>0:first=min(first,i)
        for j in range(2):bank[j]+=paid[j]
        assert advance(st,env,moves)==cash
        if i in (10,20,40):
            r['margin'+str(i)]=round(cash[s]-cash[1-s]-initial,3)
            r['net'+str(i)]=diff(bank,s)
    r.update(first=first,own=round(bank[s],3),enemy=round(bank[1-s],3))
    return r


def compare(a,b):
    assert len(a)==len(b)
    scores=defaultdict(list)
    bymap=defaultdict(float)
    for x,y in zip(a,b,strict=True):
        assert x['key']==y['key'] and x['t']==y['t']
        for k in ('margin10','margin20','margin40','net20','net40','own','enemy'):
            scores[k].append(x[k]-y[k])
        bymap[x['key'][0]]+=scores['margin40'][-1]
    changes=scores['margin40']
    return dict(n=len(a),maps=len(bymap),better=sum(v>0 for v in changes),worse=sum(v<0 for v in changes),
           positive_maps=sum(v>0 for v in bymap.values()),negative_maps=sum(v<0 for v in bymap.values()),
           median=round(median(changes),3),**{k:round(mean(v),3) for k,v in scores.items()})


def report(out,spec,base):
    archive=index()
    v=load_agent(base)
    records=readlog(out/'forks.jsonl.gz')
    assert len(records)==len(jobs(spec))
    by=defaultdict(list)
    for job,r in zip(jobs(spec),records,strict=True):
        root,arm=job
        assert r['root']==root and r['arm']==arm
    for i,root in enumerate(spec['roots']):
        key=tuple(root['key'])
        t=root['t']
        st,env=state(archive[key],t)
        ids=dict(idgen._id_dict)
        opponent=None
        for rec in records[i::len(spec['roots'])]:
            a=rec['log'][0][0][1-key[1]]
            if opponent is not None:assert opponent==a
            opponent=a
            idgen.reset()
            idgen._id_dict.update(ids)
            arm=rec['arm']
            row=ledger(root,arm,rec['log'],deepcopy(st),env,v)
            by[arm].append(row)
    summary={}
    for group in ('all',*PANEL,'crisis'):
        r={arm:[z for z in vals if (z['group'] in PANEL if group=='all' else z['group']==group)] for arm,vals in by.items()}
        summary[group]={k:compare(r[k],r['G12']) for k in ARMS14}
        summary[group]['pruning_delta']=compare(r['free_pruning'],r['fixed_score'])
        summary[group]['simplify_delta']=compare(r['core'],r['free_pruning'])
        summary[group]['extra_delta']=compare(r['unified'],r['core'])
    d=summary['all']['extra_delta']
    pick='unified' if d['margin40']>0 and d['net40']>=0 and d['positive_maps']>d['negative_maps'] else 'core'
    return dict(pick=pick,summary=summary,rows=by)


def protocol(out,paths,files,verify):
    path=out/'protocol.json'
    spec=dict(roots=select(),depth=[3,6],horizon=HORIZON,tag=TAGS,rules=RULE,source=digest(REF12),
          versions={a:digest(f) for a,f in files.items()},test_seeds=MAPS14)
    if verify or path.exists():assert spec==json.loads(path.read_bytes())
    else:write(path,spec)
    return spec


if __name__=='__main__':
    out=Path(sys.argv[1])
    paths=list(map(Path,sys.argv[2:6]))
    verify='--verify' in sys.argv
    with TemporaryDirectory() as d:
        files=variants(paths,Path(d))
        files.update(G4=paths[0],G6=paths[1])
        spec=protocol(out,paths,files,verify)
        if '--smoke' in sys.argv:
            init(files)
            print('Loaded',len(spec['roots']),'paired roots.')
            for arm in ARMS14:
                key=tuple(spec['roots'][0]['key'])
                m=module(arm,'hero14')
                st,env=state(logs[key],0)
                cmd=m.agent(benchmark.observe(st,0,0),env.configuration)
                benchmark.validate_actions(cmd,st[0].observation.players[0])
            sys.exit()
        if not verify and '--report' not in sys.argv:run(out,spec,files)
    outcome=report(out,spec,paths[1])
    if verify:assert outcome==json.loads((out/'forks.json').read_bytes())
    else:write(out/'forks.json',outcome)
    print('Verified',len(jobs(spec)),'branches. Selected',outcome['pick'])

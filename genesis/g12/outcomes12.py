"""After all games, audit long journeys for both players without selecting on actions."""
from common12 import *
from collections import defaultdict
from statistics import mean


def init(base):
    global v
    v=load_agent(base)


def replay(job):
    g,hero=job
    s=int(g['players'][1]['sha256']==hero)
    opponent=next(name for name in ('G4','G6') if HASH[name]==g['players'][1-s]['sha256'])
    st,env=benchmark.new_game(g['seed'],300)
    assert g['turns']==299 and g['status']=='completed' and layout(st[0].observation)==g['layout_sha256']
    journeys=[{},{}]
    dry=[[],[]]
    last=[0,0]
    snapshots=[[],[]]
    trips=[[],[]]
    early=[dict(work=0,first=101,bank=0.),dict(work=0,first=101,bank=0.)]
    for t,(orders,cash) in enumerate(g['actions_and_post_cash']):
        pl=st[0].observation.players
        before=[[],[]]
        for j in (0,1):
            homes=pl[j][1].values()
            for w,(p,c,k) in pl[j][2].items():
                if k!='COLLECTOR':continue
                dist=min(v.RING_DIST[p][h] for h in homes)
                if t<=279 and c>=100 and dist>=6 and w not in journeys[j]:
                    journeys[j][w]=dict(t=t,w=w,d=dist,load=round(c,3),outcome='open')
                    trips[j].append(journeys[j][w])
                if w not in journeys[j]:continue
                q=v.move_pos(p,v.ACT_TO_IDX[orders[j].get(w)])
                before[j].append((w,q in homes,c))
        bank=payments(pl,orders,v)
        for j,(funds,homes,workers,trees) in enumerate(pl):
            cargo=[c for x,c,k in workers.values() if k=='COLLECTOR']
            threatened=sum(any(k=='COLLECTOR' and c<=15 and v.RING_DIST[p][q]<=2
                            for p,c,k in pl[1-j][2].values()) for q in homes.values())
            snapshots[j].append(dict(step=t,cash=funds,cargo=round(sum(cargo),3),
                light=sum(c<=15 for c in cargo),trees=len(trees),depots=len(homes),pressure=threatened))
            if bank[j]>0:
                dry[j].append((last[j],t))
                last[j]=t+1
        if t<100:
            for j in (0,1):
                early[j]['bank']+=bank[j]
                if bank[j]>0 and early[j]['first']==101:early[j]['first']=t+1
        assert advance(st,env,orders)==cash
        after=st[0].observation.players
        for j in (0,1):
            if t<100:early[j]['work']+=len(after[j][2])
            if t==99:
                early[j]['cash']=cash[j]
                early[j]['bank']=round(early[j]['bank'],3)
            for w,home,c in before[j]:
                if not home and w in after[j][2]:continue
                row=journeys[j].pop(w)
                row.update(outcome='paid' if home else 'dead',elapsed=t+1-row['t'],deposit=round(c,3) if home else 0.)
    drought=[]
    for j in (0,1):
        dry[j].append((last[j],299))
        a,b=max(dry[j],key=lambda pair:pair[1]-pair[0])
        subset=snapshots[j][a:b]
        drought.append(dict(start=a,end=b,duration=b-a,
            both=sum(z['pressure']==z['depots'] for z in subset),
            low=sum(z['cash']<30 for z in subset),
            stranded=sum(z['cash']<30 and z['cargo']>=300 and z['trees']==0 and z['light']==0 for z in subset),
            peak=max(z['cargo'] for z in subset),
            checkpoints=[z for z in subset if z['step'] in (a,b-1,60,70,80,90,100,150,200,250,275)]))
    return dict(seed=g['seed'],seat=s,opponent=opponent,early=early,trips=trips,drought=drought)


def ci(groups):
    # Resample map clusters. Keep uneven numbers of fork-eligible seats together.
    by=defaultdict(list)
    for seed,x in groups:by[seed].append(x)
    arr=np.array([(sum(xs),len(xs)) for xs in by.values()])
    samples=np.random.default_rng(12012).integers(0,len(arr),(20000,len(arr)))
    totals=arr[samples].sum(axis=1)
    return dict(mean=round(float(arr[:,0].sum()/arr[:,1].sum()),3),
                maps=len(arr),positive=sum(sum(xs)>0 for xs in by.values()),
                ci95=np.round(np.quantile(totals[:,0]/totals[:,1],[.025,.975]),3).tolist())


def count(trips):
    paid=[r for r in trips if r['outcome']=='paid' and r['elapsed']<=20]
    return dict(n=len(trips),paid=len(paid),
                prompt=sum(r['elapsed']<=r['d']+3 for r in paid),
                dead=sum(r['outcome']=='dead' and r['elapsed']<=20 for r in trips),
                total=round(sum(r['deposit'] for r in paid),3))


def summarize(rows,folder):
    summary={}
    econ=json.loads((folder/'economy.json').read_bytes())['rows']
    for opp in ('G4','G6'):
        games=[g for g in rows if g['opponent']==opp]
        assert [(g['seed'],g['seat']) for g in games]==[(n,s) for n in FORMAL for s in (0,1)]
        results={}
        for i,label in enumerate(('G12',opp)):
            results[label]=count([z for g in games for z in g['trips'][g['seat']^i]])
            longest=[(g['seed'],g['seat'],g['drought'][g['seat']^i]) for g in games]
            results[label]['gaps']={str(t):sum(z['duration']>=t for _,_,z in longest) for t in (30,50,100)}
            results[label]['max_gap']=max(longest,key=lambda r:r[2]['duration'])[2]['duration']
        results['early']={k:ci([(g['seed'],g['early'][g['seat']][k]-g['early'][1-g['seat']][k])
                              for g in games]) for k in ('cash','work','first','bank')}
        results['long_deposit']=ci([(g['seed'],count(g['trips'][g['seat']])['total']-
                                       count(g['trips'][1-g['seat']])['total']) for g in games])
        results['full']={k:ci([(r['seed'],r['periods']['0-299'][k]) for r in econ if r['opponent']==opp])
                         for k in ('delta','bank','net')}
        summary[opp]=results
    forks=json.loads((folder/'forks.json').read_bytes())['rows']
    summary['fork_deltas']={f'{a}-{b}':{k:ci([(r['seed'],r[a][k]-r[b][k]) for r in forks])
        for k in ('net10','net20','margin20')} for a,b in
        [('direct','original'),('detour','original'),('clear','original'),('clear','direct')]}
    opening=json.loads((folder/'opening.json').read_bytes())['rows']
    summary['early_only']=ci([(r['seed'],r['diff_cash100']) for r in opening])
    return summary


if __name__=='__main__':
    folder,base=map(Path,sys.argv[1:3])
    hero=json.loads((folder/'schedule.json').read_bytes())['candidate']['sha256']
    logs=readlog(folder/'actions.jsonl.gz')
    assert len(logs)==80
    with ProcessPoolExecutor(5,initializer=init,initargs=(base,)) as pool:
        rows=list(pool.map(replay,[(g,hero) for g in logs]))
    summary=summarize(rows,folder)
    if '--verify' in sys.argv:
        assert readlog(folder/'journeys.jsonl.gz')==rows
        assert summary==json.loads((folder/'journeys.json').read_bytes())
    else:
        packed(folder/'journeys.jsonl.gz',rows)
        write(folder/'journeys.json',summary)
        print('Replayed 80 complete games and grouped long journeys by map.')

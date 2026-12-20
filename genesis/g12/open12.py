"""Paired 100-turn trials. Reuse the same deterministic G6 mirror per map."""
from common12 import *
from bundle12 import build
import statistics as stat
import arena11

BAR='Mean cash margin improvement >=35 at turn 100, >=8/12 positive pairs, both seat means positive, nonnegative worker-turn delta.'
def fresh(seeds):
    prev=arena11.SEEDS,arena11.HERE11
    try:
        arena11.SEEDS=seeds
        arena11.HERE11=HERE12
        layouts=arena11.fresh()
    finally:
        arena11.SEEDS,arena11.HERE11=prev
    prior=json.loads((PRE/'schedule.json').read_bytes())
    assert not set(layouts)&set(prior['layouts']) and not set(seeds)&set(prior['seeds'])
    return layouts


def spec(folder,base):
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as d:
        candidate=build(base,Path(d)/'early.py',True,False)
    # arena9.fresh checks exactly 20 layouts. Check extra maps in a disjoint set.
    extra=random.Random(12390452).sample(range(100_000_000,2_100_000_000),8)
    layouts=fresh(OPEN_SEEDS+extra)[:len(OPEN_SEEDS)]
    assert not set(layouts)&set(fresh(FORMAL))
    return dict(seeds=OPEN_SEEDS,layouts=layouts,candidate=candidate,baseline=G6,
                criterion=BAR,steps=100,depth=[3,5])


def init(base,path,sha):
    global v,u
    v=diagnostic(base,G6,'frozen12')
    u=diagnostic(path,sha,'early12')


def play(job):
    seed,side=job
    st,env=benchmark.new_game(seed,300)
    # Distinct runtime state per side, including the reference mirror.
    agents=[v,u]
    if side==0:agents.reverse()
    if side==-1:
        agents[1]=diagnostic(Path(v.__file__),G6,'mirror12')
    seq=[]
    for t in range(100):
        acts=[m.agent(benchmark.observe(st,s,t),env.configuration) for s,m in enumerate(agents)]
        seq.append([acts,advance(st,env,acts)])
    return dict(seed=seed,side=side,steps=seq)


def metrics(row,layout_hash,v):
    st,env=benchmark.new_game(row['seed'],300)
    assert layout(st[0].observation)==layout_hash and len(row['steps'])==100
    bank=np.zeros(2)
    first=[101,101]
    wt=np.zeros(2)
    result=[{},{}]
    for t,(a,cash) in enumerate(row['steps'],1):
        pre=st[0].observation.players
        paid=payments(pre,a,v)
        bank+=paid
        assert advance(st,env,a)==cash
        for s,p in enumerate(st[0].observation.players):
            wt[s]+=len(p[2])
            if paid[s]>0 and first[s]==101:first[s]=t
            if t in (25,50,100):
                result[s][str(t)]=dict(cash=float(p[0]),income=round(float(bank[s]),3),
                     active=len(p[2]),worker_turns=float(wt[s]),cargo=round(sum(z[1] for z in p[2].values()),3),trees=len(p[3]))
    for s in (0,1):result[s]['first']=first[s]
    return result


def summary(rows,protocol,base):
    ref=load_agent(base)
    out=[]
    assert len(rows)==len(OPEN_SEEDS)*3
    for i,seed in enumerate(OPEN_SEEDS):
        games=rows[i*3:i*3+3]
        assert [(r['seed'],r['side']) for r in games]==[(seed,s) for s in (-1,0,1)]
        mirror,*tests=[metrics(r,protocol['layouts'][i],ref) for r in games]
        for s,new in enumerate(tests):
            row=dict(seed=seed,seat=s,before=mirror,after=new,first=new[s]['first']-mirror[s]['first'])
            for t in ('25','50','100'):
                for k in mirror[s][t]:
                    row[k+t]=round(new[s][t][k]-mirror[s][t][k],3)
                    row['diff_'+k+t]=round(row[k+t]+mirror[1-s][t][k]-new[1-s][t][k],3)
            out.append(row)
    avg={k:round(stat.mean(r[k] for r in out),3) for k in out[0] if k not in ('before','after','seed','seat')}
    seats=[round(stat.mean(r['diff_cash100'] for r in out if r['seat']==s),3) for s in (0,1)]
    positive=sum(x['diff_cash100']+y['diff_cash100']>0 for x,y in zip(out[::2],out[1::2]))
    adopt=avg['diff_cash100']>=35 and positive>=8 and min(seats)>0 and avg['worker_turns100']>=0
    return dict(adopt=adopt,average=avg,seats=seats,positive=positive,rows=out)


if __name__=='__main__':
    folder,base=map(Path,sys.argv[1:3])
    verify='--verify' in sys.argv
    protocol=spec(folder,base)
    file=folder/'open-schedule.json'
    if verify or file.exists():assert protocol==json.loads(file.read_bytes())
    else:write(file,protocol)
    if not verify and '--report' not in sys.argv:
        path=folder/'early.py'
        assert build(base,path,True,False)==protocol['candidate']
        with ProcessPoolExecutor(8,initializer=init,initargs=(base,path,digest(path))) as pool:
            logs=list(pool.map(play,[(n,s) for n in OPEN_SEEDS for s in (-1,0,1)]))
        packed(folder/'opening.jsonl.gz',logs)
    result=summary(readlog(folder/'opening.jsonl.gz'),protocol,base)
    if verify:assert result==json.loads((folder/'opening.json').read_bytes())
    else:write(folder/'opening.json',result)
    print(result['adopt'],result['positive'],result['seats'],result['average'])

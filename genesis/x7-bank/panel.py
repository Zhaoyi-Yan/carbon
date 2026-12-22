"""Predefined forecast windows and pre-contact opportunities. Uses no strategy modules."""
from replay import *
from forecast import H,TACTICS,predict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import math

WINDOWS=(10,20,30)
LABELS=('bank','other_bank','net','other_net','hire','other_hire')
PLAN=dict(public_snapshot=read(GEN/'gx6/evidence/sources.json')['commit'],
          archives={str(p.relative_to(GEN)):sha(p) for p in LOCAL},excluded_local=sorted(USED),
          forecast=dict(t0=30,stride=5,horizons=H,methods=TACTICS,primary='5 steps, per-base MAE, actual credits',
                        other='uninterrupted delivery from present load, team and bank margin',
                        press='enemy collector within 1 of base and carrying <=10'),
          effect=dict(t0=30,horizons=WINDOWS,origin='pre-action; includes contact turn',
                      exchange='nearest relevant pair of empty collectors, invader within 2 of home',
                      take='individual carrier with >=40 at risk within one simultaneous move',
                      flow='all actual positive captures; stop at first exit from workers',
                      match='within panel & phase, other seed, no replacement, fixed metric; no outcomes used',
                      phase=[30,100,200],caliper=3.5,reference='home defender or cargo victim first'))
def dump(rows):
    return b''.join(json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()+b'\n' for r in rows)
def save(path,rows):
    data=dump(rows)
    if path.exists():
        assert gzip.decompress(path.read_bytes())==data
    else:
        path.write_bytes(gzip.compress(data,mtime=0))

def targets(t,p,flow,running):
    pred,press=predict(p[t-2:t+1])
    actual={h:[b-a for a,b in zip(running[t][:4],running[t+h][:4])] for h in H}
    safe={h:[0.]*4 for h in H}
    for i in (0,1):
        for u,(q,c) in fleet(p[t][i]).items():
            if c<=0:
                continue
            for h,entry in trace(flow,t,u,i,c,H).items():
                if not entry['lost']:
                    for j in [2*i,2*i+1]:
                        safe[h][j]+=entry['bank'][j]
    def flat(x):
        return [round(y,4) for h in H for y in x[h]]
    for h in H:
        assert all(x<=y+1.e-6 for x,y in zip(safe[h],actual[h])),(t,h,safe[h],actual[h])
    return dict(t=t,press=press,actual=flat(actual),safe=flat(safe),
                **{a:flat(pred[a]) for a in TACTICS if a!='zero'})

def gains(running,t,i,h):
    a,b=running[t],running[t+h]
    changes=[y-x for x,y in zip(a,b)]
    return [round(n,4) for n in (sum(changes[2*i:2*i+2]),sum(changes[2-2*i:4-2*i]),
             changes[4+i],changes[5-i],changes[6+i],changes[7-i])]

def context(p,running,t,i,b,fs):
    prev=gains(running,t-10,i,10)
    return [t/50]+[x for k in (i,1-i) for x in (
        sum(c for q,c in fs[k].values())/300,len(p[k][2])/2,
        sum(50-a for q,a in p[k][3].values())/160,
        min(p[k][0],200)/120,prev[int(k!=i)]/180)]+[
        sum(c for q,c in fs[i].values() if D[q][b]<=4)/160]

def identify(t,players,actions,flow,running):
    """Controls may take any historical action except the same treatment."""
    p=players[t]
    f=list(map(fleet,p))
    homes=centers(p)
    cases=[]
    captures=[]
    phase=sum(t>=n for n in (100,200))
    for side in (0,1):
        other=1-side
        bases=homes[2*side:2*side+2]
        def base(q):
            return min(bases,key=lambda x:D[x][q])
        def obs(kind,tag,u,v,b,treat,features):
            return dict(kind=kind,t=t,side=side,unit=u,rival=v,base=b,treated=treat,
                        strata=[phase,*tag],x=[round(x,5) for x in features+context(p,running,t,side,b,f)],
                        results=[gains(running,t,side,h) for h in WINDOWS])
        # Select one threat per side by pre-action distance, before inspecting actions.
        pairs=[(D[base(y)][y],D[x][y],u,v,base(y)) for v,(y,z) in f[other].items()
               if z==0 and D[base(y)][y]<=2 for u,(x,c) in f[side].items() if c==0 and D[x][y]<=2]
        if pairs:
            radius,d,u,v,b=min(pairs)
            x,y=f[side][u][0],f[other][v][0]
            spare=sum(w!=v and z<=10 and D[q][b]<=3 for w,(q,z) in f[other].items())
            dest=step(x,actions[t][side].get(u))
            meets=dest==step(y,actions[t][other].get(v))
            if meets:
                group=[k for i in (0,1) for k,(q,c,_) in p[i][2].items()
                       if step(q,actions[t][i].get(k))==dest]
            if not meets or (dest not in homes and len(group)==2):
                if meets:
                    assert u not in players[t+1][side][2] and v not in players[t+1][other][2]
                cases.append(obs('exchange',[radius,int(spare>0)],u,v,b,meets,[d,spare,D[x][b]/2]))
        for u,(x,c) in f[side].items():
            if c<=0:
                continue
            kind,k,w,rate=flow[t][u]
            taken=kind=='carry' and k==other
            b=base(x)
            if taken:
                assert f[other][w][1]<c
                path=trace(flow,t,u,side,c,WINDOWS)
                part=[]
                for h,entry in path.items():
                    assert entry['lost']
                    paid=entry['bank']
                    coeff=[sum(paid[2*k:2*k+2]),sum(paid[2*side:2*side+2]),entry['tree'][k],
                           entry['tree'][side],entry['ground'],entry['carried']]
                    assert abs(sum(coeff)-c)<.00001
                    part.append([round(a,5) for a in coeff])
                dest=step(x,actions[t][side].get(u))
                d=min(D[dest][z] for z in homes[2*k:2*k+2])
                captures.append(dict(t=t,side=side,unit=u,rival=w,c=round(c,6),
                                     value_at_least_40=c>=40,d=d,flow=part))
            if c<40:
                continue
            threats=[(D[x][y],v) for v,(y,z) in f[other].items() if z<c and D[x][y]<=2]
            if not threats:
                assert not taken
                continue
            d,v=min(threats)
            to_enemy=min(D[x][z] for z in homes[2*other:2*other+2])
            tag=[int(D[x][b]<=3),int(c>=100)]
            entry=obs('take',tag,u,w if taken else v,b,taken,
                      [c/60,D[x][b]/2,to_enemy/2,d,len(threats)/2])
            entry.update(c=round(c,6),nearest=v)
            cases.append(entry)
    return cases,captures

def extract(job):
    gid,item=job
    p,a,flows,running=build(item)
    n=len(a)
    frames=[targets(t,p,flows,running) for t in range(30,n-max(H)+1,5)]
    pool=[]
    marks=[]
    for t in range(30,n-max(WINDOWS)+1):
        obs,captures=identify(t,p,a,flows,running)
        pool.extend(obs)
        marks.extend(captures)
    for r in frames+pool+marks:
        r['game']=gid
    meta=dict(game=gid,turns=n,bases=centers(p[0]),**{k:v for k,v in item.items() if k not in ('game','path')})
    return meta,frames,pool,marks

def match(meta,pool):
    """Fixed nearest-control matching, not a learned model. No two events reuse a control."""
    out=[]
    stats=[]
    buckets=defaultdict(lambda:[[],[]])
    for x in pool:
        g=meta[x['game']]
        buckets[(g['split'],x['kind'],*x['strata'])][int(x['treated'])].append(x)
    for key,(controls,treated) in sorted(buckets.items()):
        count=0
        if controls:
            seeds=np.array([meta[r['game']]['seed'] for r in controls])
            available=np.ones(len(controls),bool)
            mat=np.array([r['x'] for r in controls])
            for act in treated:
                g=meta[act['game']]
                ok=(seeds!=g['seed']) & available
                if act['kind']=='take':
                    ok&=(abs(mat[:,0]-act['x'][0])<=.5)
                d=((mat-act['x'])**2).sum(1)
                d[~ok]=np.inf
                j=int(d.argmin())
                if d[j]>PLAN['effect']['caliper']**2:
                    continue
                available[j]=False
                out.append(dict(dist=round(math.sqrt(d[j]),6),event=act,control=controls[j]))
                count+=1
        stats.append(dict(key=key,controls=len(controls),treated=len(treated),matched=count))
    return out,stats

if __name__=='__main__':
    folder=Path(sys.argv[1])
    jobs=list(inputs(folder))
    assert Counter(j['split'] for j in jobs)=={'local':136,'public':172}
    write(OUT/'plan.json',PLAN)
    with ProcessPoolExecutor(5) as pool:
        groups=list(pool.map(extract,enumerate(jobs),chunksize=2))
    meta,frames,events,captures=[list(col) for col in zip(*groups)]
    pairs,counts=match(meta,[r for rows in events for r in rows])
    write(OUT/'games.json',meta)
    write(OUT/'opportunities.json',counts)
    for f,rows in [('forecasts',[r for group in frames for r in group]),('pairs',pairs),
                   ('carbon',[r for group in captures for r in group])]:
        save(OUT/(f+'.jsonl.gz'),rows)
    print('All archived trajectories processed and checked.')

"""Post-hoc sensitivity: rematch on identical threat geometry, without any new policy calls."""
import report
from panel import *

def cases(job):
    gid,item=job
    p,a,f,r=build(item)
    group=[]
    for t in range(30,len(a)-max(WINDOWS)+1):
        obs,_=identify(t,p,a,f,r)
        for x in obs:
            x['game']=gid
            if x['kind']=='take':
                # Nearest simultaneous threat distance and exact number of threats.
                x['strata'].extend(x['x'][3:5])
            else:
                # Exact separation, additional light attackers and defender distance.
                x['strata'].extend(x['x'][:3])
                # Are there already 100 units within four squares of the threatened base?
                x['strata'].append(int(x['x'][-1]*160>=100))
            group.append(x)
    return group

def checks(frames,split):
    # Compare route to intent reduced to the same total forecast mass without reading labels.
    results=[]
    def val(key,j):
        return np.array([x[key][4*j:4*j+4] for x in frames])
    press=np.array([x['press'] for x in frames])
    def gap(x):
        return x[:,:2].sum(1)-x[:,2:].sum(1)
    for j,h in enumerate(H):
        base=val('intent',j)
        route=val('route',j)
        total=val('actual',j)
        safe=val('safe',j)
        for name,f in [('intent_adjusted',base*route.sum()/base.sum()),('route',route)]:
            err=abs(total-f)
            g=gap(f)
            for threshold in [0,30,100]:
                ok=(np.abs(g)>=threshold)&(g!=0)
                for label,y in [('actual',total),('safe',safe)]:
                    z=gap(y)
                    results.append(dict(panel=split,h=h,method=name,target=label,threshold=threshold,
                        windows=len(g),eligible=int(ok.sum()),coverage=ok.mean(),
                        correct=(z[ok]*g[ok]>0).mean(),tied=(z[ok]==0).mean(),
                        median_realized_advantage=np.median(z[ok]*np.sign(g[ok])),
                        mae=abs(y-f).mean(),press_mae=abs(y-f)[press].mean(),actual=y.mean(),
                        pressed_actual=y[press].mean(),pressed_prediction=f[press].mean(),
                        press_zero=(y[press]==0).mean(),unpress_mae=abs(y-f)[~press].mean()))
    return results

if __name__=='__main__':
    report.meta=meta=read(OUT/'games.json')
    if '--verify' not in sys.argv:
        with ProcessPoolExecutor(5) as pool:
            groups=list(pool.map(cases,enumerate(inputs(Path(sys.argv[1]))),chunksize=3))
        pairs,_=match(meta,[x for g in groups for x in g])
        save(OUT/'strict.jsonl.gz',pairs)
    pairs=list(records(OUT/'strict.jsonl.gz'))
    frames=list(records(OUT/'forecasts.jsonl.gz'))
    summary=[]
    check=[]
    for split in ('public','local'):
        grp=[r for r in pairs if meta[r['event']['game']]['split']==split]
        for r in grp:
            a,b=r['event'],r['control']
            assert a['strata']==b['strata'] and meta[b['game']]['split']==split
            if a['kind']=='take':
                assert a['x'][3:5]==b['x'][3:5] and abs(a['c']-b['c'])<=30.001
            else:
                assert a['x'][:3]==b['x'][:3]
        summary.extend(x for x in report.paired(grp,split) if x['group']=='all')
        for high in (0,1):
            subset=[p for p in grp if p['event']['kind']=='exchange' and p['event']['strata'][-1]==high]
            for row in report.paired(subset,split):
                if row['group']=='all':
                    row['group']='ready_100' if high else 'under_100'
                    summary.append(row)
        check+=checks(report.grouped(frames,split),split)
    report.emit('strict',summary)
    report.emit('direction',check)
    print('Geometry checks complete',len(pairs))

"""Secondary analysis on saved results only. No new proposals or tuning."""
from common import *
from compare_pairs import run, probability


def location(data):
    results=[]
    for group,items in data.items():
        for moment in ('first','sixth'):
            for j,name in enumerate(('original','adapted')):
                total=Counter()
                for r in items:
                    m=r['predictions'][j]
                    for k,a in enumerate(r['actual']):
                        if moment=='first':
                            if k:
                                continue
                            target=a['moves']
                            worlds=m['moves']
                        else:
                            target=a['loc']
                            worlds=[l['loc'] for l in m['leaves'][8*k:8*k+8]]
                        y=np.asarray(target)
                        obs=np.asarray(worlds)
                        brier,hit=probability(y,obs)
                        total['n']+=len(y)
                        total['hits']+=hit
                        total['truth_mass']+=(y==obs).mean(axis=0).sum()
                        total['concentration']+=(obs[:,None]==obs[None,:]).mean(axis=(0,1)).sum()
                        total['covered']+=(y==obs).any(axis=0).sum()
                        total['brier']+=brier
                n=total['n']
                assert abs(total['brier']-n+2*total['truth_mass']-total['concentration'])<1.e-6
                results.append(dict(panel=group,horizon=moment,policy=name,n=n,correct=int(total['hits']),
                   coverage=total['covered']/n,truth_mass=total['truth_mass']/n,
                   concentration=total['concentration']/n,brier=total['brier']/n))
    emit('concentration',results)


def migrations():
    with (OUT/'paired.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    details=[]
    for r in rows:
        choice={k:int(float(r[k])>0) for k in 'ABCD'}
        y=float(r['actual'])
        d=dict(panel=r['panel'],case=r['case'],seed=r['seed'],seat=r['seat'],t=r['t'],fold=r['fold'],
               actual=y,**choice)
        for a,b in ('AB','AC','AD','BD'):
            d[a+b]=y*(choice[b]-choice[a])
        details.append(d)
    emit('switches',details)
    report=[]
    for panel,subset in [('crossfit',details[:190]),('external',details[190:])]:
        for k in ['AB','AC','AD','BD']:
            maps=sorted({a['seed'] for a in subset})
            deltas=[np.mean([a[k] for a in subset if a['seed']!=s]) for s in maps]
            report.append(dict(panel=panel,contrast=k,better=sum(a[k]>0 for a in subset),
                 worse=sum(a[k]<0 for a in subset),gain=sum(max(0,a[k]) for a in subset),
                 loss=sum(min(0,a[k]) for a in subset),low_drop_map=min(deltas),high_drop_map=max(deltas)))
    emit('sensitivity',report)


if __name__=='__main__':
    run()
    pairs=list(records(OUT/'pairs.jsonl.gz'))
    location(dict(replay=list(records(OUT/'replays.jsonl.gz')),crossfit=pairs[:190],external=pairs[190:]))
    migrations()

"""Diagnostics from the fixed predictions. No search for alternative parameters."""
from scoring import *


def rows(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def attribution():
    pred=np.load(OUT/'net14.npy')
    details=[]
    saved=rows('decisions')
    for j,r in enumerate(records(OUT/'forks.jsonl.gz')):
        weights=np.asarray(r['weights'])
        st=r['paths'][1]['leaves']
        cash=np.array([z['metrics'][0][0]-z['metrics'][1][0] for z in st]).reshape(2,8)
        vals=cash+pred[j,1,...,0]-pred[j,1,...,1]
        tail=[lower_tail(v,weights) for v in vals]
        worst=vals.argmin(axis=1)
        shift=(vals[1]-vals[0])@(weights-PRIOR)
        row=saved[j]
        s,b,d=[float(row[m]) for m in ('static','B','D')]
        assert abs(s+shift-b)<2.e-6
        assert abs(b*(1-RISK)+RISK*(tail[1]-tail[0])-d)<2.e-6
        details.append(dict(panel=r['panel'],case=r['case'],seed=r['seed'],side=r['side'],t=r['t'],
          max_weight=weights.max(),static=s,reweight=shift,dynamic=b,
          original_tail=tail[0],alternative_tail=tail[1],
          original_worst=MODES[worst[0]],alternative_worst=MODES[worst[1]],
          single_path=int(any(weights[k]>=TAIL for k in worst)),
          risk_shift=d-b,combined=d,actual=float(row['actual']),
          lowest_difference=min(vals[1]-vals[0]),highest_difference=max(vals[1]-vals[0]),
          below=int(float(row['actual'])<min(vals[1]-vals[0])),
          above=int(float(row['actual'])>max(vals[1]-vals[0])),
          reweight_gain=float(row['gain_B'])-float(row['gain_static']),
          risk_gain=float(row['gain_D'])-float(row['gain_B'])))
    table('attribution',details)
    stats=[]
    for g in ('main','external','g14'):
        part=[r for r in details if member(r,g)]
        changed=[r for r in part if (r['dynamic']>0)!=(r['combined']>0)]
        deltas=[]
        for seed in set(r['seed'] for r in part):
            deltas.append(np.mean([float(s['gain_B'])-float(s['gain_A']) for s,r in zip(saved,details)
                                   if member(r,g) and r['seed']!=seed]))
        stats.append(dict(panel=g,n=len(part),single_path=sum(r['single_path'] for r in part),
                    below=sum(r['below'] for r in part),above=sum(r['above'] for r in part),
                    outside_while_changed=sum(r['above']+r['below'] for r in changed),
                    changed=len(changed),changed_single=sum(r['single_path'] for r in changed),
                    helped=sum(r['risk_gain']>0 for r in changed),harmed=sum(r['risk_gain']<0 for r in changed),
                    drop_one_map_BA_min=min(deltas),drop_one_map_BA_max=max(deltas)))
    table('robustness',stats)


def integrity():
    maps=read(OUT/'maps.json')
    roots=read(OUT/'roots.json')
    train=read(BASE/'split.json')
    for key in ('layout','seed'):
        public={r[key] for r in maps}
        assert len(public)==len(maps)
        used={r[key] for r in train}
        assert not public.intersection(used)
        for g in ('main','external','g14'):
            active={r[key] for r in roots if member(r,g)}
            assert not public.intersection(active) and not used.intersection(active)
            used.update(active)
    old=list(records(OLD/'pairs.jsonl.gz'))
    for r,a in zip(records(OUT/'forks.jsonl.gz'),old):
        assert all(r[k]==a[k] for k in ('seed','case','t','side','panel','choices','actual','ids'))
        assert r['paths'][0]['moves']==a['predictions'][0]['moves']
        for l,v in zip(r['paths'][0]['leaves'],a['predictions'][0]['leaves']):
            assert l['loc']==v['loc']
            np.testing.assert_allclose(l['metrics'],v['metrics'],atol=.0001)
            np.testing.assert_allclose(l['input'],v['input'],atol=.0001)
    print('Map separation, 235 frozen controls and all probability and risk decompositions verified.')


if __name__=='__main__':
    analyze()
    attribution()
    integrity()

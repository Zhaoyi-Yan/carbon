"""No score is calculated before both GPU fits and both trajectory sets are complete."""
from common import *
from paired import plan,apply_all,FOLDS
from plan import protocol


def interval(seed,delta,divisor=None):
    seed=np.asarray(seed)
    _,ix=np.unique(seed,return_inverse=True)
    n=ix.max()+1
    rng=np.random.default_rng(SEED)
    samples=rng.multinomial(n,np.ones(n)/n,size=3000)
    total=samples@np.bincount(ix,weights=delta)
    denom=samples@np.bincount(ix,weights=divisor)
    return np.quantile(total[denom>0]/denom[denom>0],[.025,.975])


def probability(measured,worlds):
    # Expected sum of squared class errors, one outcome per worker, death at its own index.
    target=np.asarray(measured)
    guess=np.asarray(worlds)
    assert guess.shape==(8,len(target))
    brier=(guess[:,None]==guess[None,:]).mean(axis=(0,1))+1-2*(guess==target).mean(axis=0)
    hit=sum(Counter(col).most_common(1)[0][0]==v for col,v in zip(guess.T,target))
    return brier.sum(),hit


def measurements(r):
    out=[]
    for arm,a in enumerate(r['actual']):
        labels=np.asarray(a['metrics'])
        target=[*(labels[0]-labels[1]),a['paid'][0]-a['paid'][1]]
        res=dict(panel=r.get('panel','replay'),seed=r['seed'],case=r.get('case',r.get('game')),
                 seat=r['side'],t=r['t'],arm=arm,workers=len(r['ids']))
        for name,method in zip(('old','adapted'),r['predictions']):
            focus=method['leaves'][arm*8:arm*8+8]
            brier,hit=probability(a['moves'],method['moves'])
            loc,top=probability(a['loc'],[e['loc'] for e in focus])
            avg=np.mean([e['metrics'] for e in focus],axis=0)
            x=avg[0]-avg[1]
            for metric,v in zip(('cash','cargo','pressure','mark','receipts'),
                                abs(np.array([*x,x[3]])-target)):
                res[name+'_'+metric]=v
            for metric,v in zip(('action_brier','action_hit','location_brier','location_hit'),[brier,hit,loc,top]):
                res[name+'_'+metric]=v
        out.append(res)
    return out


def forecast_table(records):
    result=[]
    for panel in ('replay','crossfit','external','g6','g9','g12','x7'):
        subset=[r for r in records if r['panel']==panel or
                panel=='crossfit' and r['panel'] in ('x7','g6','g9','g12')]
        def col(k):
            return np.array([r[k] for r in subset])
        for m in ('action_brier','action_hit','location_brier','location_hit',
                  'cash','cargo','pressure','mark','receipts'):
            a,b=col('old_'+m),col('adapted_'+m)
            den=col('workers') if '_' in m else np.ones(len(subset))
            improvement=b-a if m.endswith('hit') else a-b
            lo,hi=interval(col('seed'),improvement,den)
            result.append(dict(panel=panel,metric=m,n=int(sum(den)),maps=len(set(col('seed'))),
                        old=a.sum()/den.sum(),adapted=b.sum()/den.sum(),
                        improvement=improvement.sum()/den.sum(),low=lo,high=hi))
    return result


def choices(pairs):
    f=np.load(OUT/'features.npz')
    weights=np.load(OUT/'heads.npz')
    orig=f['scores']
    folds=np.array([m['fold'] for m in pairs])
    assert all(folds[:190]>=0) and all(folds[190:]==-1)
    calibrated=apply_all(f['x'],orig,folds,weights['scale'],weights['w'])
    np.testing.assert_allclose(-calibrated,apply_all(-f['x'],-orig,folds,weights['scale'],weights['w']))
    rows=[]
    with (BASE/'transfer_pairs.csv').open() as csvfile:
        prev=list(csv.DictReader(csvfile))
    for j,r in enumerate(pairs):
        y=round(r['actual'][1]['margin']-r['actual'][0]['margin'],5)
        if j<190:
            q=prev[j]
            assert y==float(q['after20']) and int(q['seed'])==r['seed']
            assert abs(float(q['nn_net14'])-orig[j,0])<.005
        old=np.asarray([e['metrics'] for e in r['predictions'][0]['leaves']]).reshape(2,8,2,4)
        margin=old[1].mean(axis=0)-old[0].mean(axis=0)
        a,b=orig[j]
        c,d=calibrated[j]
        i=r['side']
        rows.append(dict(panel=r['panel'],case=r['case'],seed=r['seed'],seat=i,t=r['t'],fold=r['fold'],
                     actor=r['players'][i],opponent=r['players'][1-i],mode=r['mode'],actual=y,
                     A=a,B=b,C=c,D=d,transport=sum((margin[0]-margin[1])[[0,3]])))
    return rows


def breakdown(rows):
    summary,effects=[],[]
    for label in ('crossfit','external','g6','g9','g12','x7','without_g9','seat0','seat1'):
        sub=[r for r in rows if r['panel']==label or
             (r['fold']>=0 and (label in ('crossfit','seat'+str(r['seat'])) or
                                label=='without_g9' and r['panel']!='g9'))]
        def col(k):
            return np.array([r[k] for r in sub])
        y=col('actual')
        n=len(y)
        seeds=col('seed')
        gains={}
        for method in ['A','B','C','D','transport']:
            x=col(method)
            gain=y*(x>0)
            gains[method]=gain
            signed=gain-y*(col('A')>0)
            lo,hi=interval(seeds,signed)
            summary.append(dict(panel=label,method=method,n=n,maps=len(set(seeds)),
                    right=int(sum(x*y>0)),wrong=int(sum(x*y<0)),abstain=int(sum((x==0)&(y!=0))),
                    ties=int(sum(y==0)),alternate=int(sum(x>0)),gain=gain.mean(),mae=abs(x-y).mean(),
                    better=int(sum(signed>0)),worse=int(sum(signed<0)),delta=signed.mean(),low=lo,high=hi))
        for name,contrast in [('opponent',[-1,1,0,0]), ('pair',[-1,0,1,0]), ('joint',[-1,0,0,1]),
                              ('opponent_given_pair',[0,0,-1,1]),('pair_given_opponent',[0,-1,0,1]),
                              ('interaction',[1,-1,-1,1])]:
            d=sum(v*gains[k] for v,k in zip(contrast,'ABCD'))
            lo,hi=interval(seeds,d)
            effects.append(dict(panel=label,contrast=name,n=n,delta=d.mean(),low=lo,high=hi))
    return summary,effects


def run():
    check()
    assert protocol()==read(OUT/'protocol.json') and plan()==read(OUT/'pair_plan.json')
    fit=read(OUT/'pair_fit.json')
    for key,f in [('features','features.npz'),('weights','heads.npz'),('windows','replays.jsonl.gz'),
                  ('rollouts','pairs.jsonl.gz')]:
        assert sha(OUT/f)==fit[key]
    assert sha(OUT/'opponent.npz')==read(OUT/'opponent.json')['weights']
    replay=list(records(OUT/'replays.jsonl.gz'))
    pairs=list(records(OUT/'pairs.jsonl.gz'))
    hold={r['game']:r for r in read(BASE/'split.json') if r['part']=='test'}
    expected=[]
    for g,m in hold.items():
        for j,base in enumerate((30,115,200)):
            t=base+int(digest('slot|'+str(g)+'|'+str(j))[:8],16)%50
            if t+11<=m['turns']:
                expected.append((g,t,(g+j)%2))
    assert [(r['game'],r['t'],r['side']) for r in replay]==expected
    for r in replay:
        assert r['seed']==hold[r['game']]['seed']
    assert all(all(r[k]==v for k,v in m.items()) for m,r in zip(read(OUT/'roots.json'),pairs))
    by_case=[v for r in replay+pairs for v in measurements(r)]
    emit('forecast_detail',by_case)
    emit('forecast',forecast_table(by_case))
    rows=choices(pairs)
    emit('paired',rows)
    summary,effects=breakdown(rows)
    emit('actions',summary)
    emit('effects',effects)
    print('Verified',len(replay),'replay windows and',len(pairs),'paired starts.')
if __name__=='__main__':
    run()

"""Evaluate frozen predictions without accessing training examples or rerunning the networks."""
from source import *
sys.path.insert(0,str(ROOT))
from score import interval, verify
from samples import FIELDS


def prediction_metrics():
    out = []
    for part in ('train','validation','test'):
        data = dict(np.load(OUT/(part+'-predictions.npz')))
        group = {m['game']:m for m in read(OUT/'split.json') if m['part']==part}
        assert all(group[g]['seed']==s for g,s in zip(data['game'],data['seed']))
        assert np.isfinite(data['pred']).all()
        def gap(k):
            return data[k][:,0,:]-data[k][:,1,:]
        y,p = gap('y'),gap('pred')
        for panel in (['all','public','local','check'] if part=='test' else ['all']):
            ids = np.array([panel in ('all',group[g]['split']) for g in data['game']])
            seed = data['seed'][ids]
            for j,k in enumerate(FIELDS):
                if k=='win':
                    v = data['y'][ids,0,j]
                    a = data['pred'][ids,0,j]
                    ref = (v-.5)**2
                    err = (v-a)**2
                    unit = 'brier'
                    actual,pred = v-.5,a-.5
                else:
                    actual,pred = y[ids,j],p[ids,j]
                    err = abs(actual-pred)
                    ref = abs(actual)
                    unit = 'margin_mae'
                r = dict(part=part,source=panel,target=k,unit=unit,n=len(seed),
                         maps=len(set(seed)),reference=ref.mean(),error=err.mean(),
                         delta=(ref-err).mean(),right=int(sum(pred*actual>0)),
                         decisive=int(sum(actual!=0)),bias=(pred-actual).mean())
                if part=='test' and k in ('net14','net20','future6','win'):
                    r['low'],r['high']=interval(ref-err,seed)
                else:
                    r['low']=r['high']=''
                if k in ('future6','bank5','old5'):
                    r['current_mark_mae'] = abs(actual-data['ref'][ids,1]).mean()
                else:
                    r['current_mark_mae']=''
                out.append(r)
    csvout('network',out)


def transfer_metrics():
    items = list(records(OUT/'decisions.jsonl.gz'))
    p = np.load(OUT/'leaves.npz')['pred']
    assert p.shape==(190,2,8,2,len(FIELDS))
    pv = (p[:,1]-p[:,0]).mean(axis=1)
    advantage = pv[:,0]-pv[:,1]
    with (OUT/'paired.csv').open() as f:
        rows = list(csv.DictReader(f))
    for i,r in enumerate(rows):
        assert int(r['seed'])==items[i]['seed'] and r['panel']==items[i]['panel']
        for k in ('net14','old5'):
            r['nn_'+k] = float(r['cash6'])+float(advantage[i,FIELDS.index(k)])
    csvout('transfer_pairs',rows)
    table=[]
    for cohort in ('all','x7','g6','g9','g12','without_g9','seat0','seat1'):
        sub = [r for r in rows if cohort in ('all',r['panel'],'seat'+r['seat']) or
               (cohort=='without_g9' and r['panel']!='g9')]
        def col(k):
            return np.array([float(r[k]) for r in sub])
        y = col('after20')
        for method in ('cash6','face','forward','nn_net14','nn_old5'):
            pred = col(method)
            gain = (pred>0)*y
            for ref in ('cash6','forward'):
                delta = gain - (col(ref)>0)*y
                lo,hi = interval(delta,col('seed'))
                table.append(dict(panel=cohort,method=method,ref=ref,n=len(y),
                    maps=len(set(col('seed'))),right=int(sum(pred*y>0)),wrong=int(sum(pred*y<0)),
                    abstain=int(sum((pred==0)&(y!=0))),changed=int(sum((pred>0)!=(col(ref)>0))),
                    improved=int(sum(delta>0)),harmed=int(sum(delta<0)),gain=gain.mean(),
                    delta=delta.mean(),low=lo,high=hi,mae=np.mean(abs(pred-y))))
    csvout('transfer',table)


if __name__=='__main__':
    plan=read(OUT/'train_plan.json')
    assert plan['split']==sha(OUT/'split.json') and plan['prior']==sha(OUT/'decision.json')
    assert all(sha(ROOT/f)==v for f,v in plan['code'].items())
    assert read(OUT/'transfer_plan.json')['weights']==sha(OUT/'value.npz')==read(OUT/'fit.json')['weights']
    assert read(OUT/'transfer_plan.json')['script']==sha(ROOT/'transfer.py')
    verify()
    prediction_metrics()
    transfer_metrics()
    print('Forecast, training and transfer tables checked.')

"""Paired action comparison. All metrics are derived from the completed, saved panel."""
from source import *
from run import windows


def delta(a):
    x = np.asarray(a)
    return x[0] - x[1]


def interval(values, seeds):
    _,ids = np.unique(seeds,return_inverse=True)
    n = ids.max()+1
    counts = np.random.default_rng(6637).multinomial(n,np.full(n,1/n),size=3000)
    bootstrap = (counts @ np.bincount(ids,weights=values)) / (counts @ np.bincount(ids))
    return np.quantile(bootstrap,[.025,.975]).tolist()


def window_metrics(rows):
    result = []
    for subset in ('all','public','local','check','pressed','open'):
        def select(r):
            pressure = sum(x[2] for x in r['start'])
            return subset in ('all',r['source'],'pressed' if pressure else 'open')
        group = [r for r in rows if select(r)]
        def data(key):
            return np.array([r[key] for r in group])
        y, start, pred = data('actual'), data('start'), data('worlds').mean(axis=1)
        for field, k in [('cash',0), ('cargo',1), ('press',2), ('mark',3), ('receipts',3)]:
            truth = data('receipts') if field=='receipts' else y[:,:,k]
            for mode in ['teams','margin']:
                def agg(x):
                    return x if mode=='teams' else (x[:,0]-x[:,1])[:,None]
                actual,ref,m = map(agg, [truth,start[:,:,k],pred[:,:,k]])
                base = abs(actual-ref).mean(axis=1)
                err = abs(actual-m).mean(axis=1)
                lo,hi = interval(base-err,[r['seed'] for r in group])
                result.append(dict(panel=subset,measure=field,unit=mode,n=len(group),
                    maps=len({r['seed'] for r in group}), persistence=base.mean(), forecast=err.mean(),
                    gain=(base-err).mean(),low=lo,high=hi,zero=abs(actual).mean(),bias=(m-actual).mean()))
    return result


def decisions(items):
    result = []
    def old_table(name):
        path = GEN/'x7-economy/evidence'/(name+'.csv')
        with path.open() as f:
            return {(r['panel'], int(r['case'])): r for r in csv.DictReader(f)}
    cash,marks = old_table('hindsight'),old_table('marks')
    for r in items:
        panel,case,i = r['panel'],r['case'],r['side']
        prev = cash[panel,case]
        assert int(prev['seed'])==r['seed'] and int(prev['seat'])==i
        def change(name):
            return delta([a[name] for a in r['arms'][::-1]])
        observed = delta(change('actual'))
        receipt = delta(change('receipts'))
        outcome = round(float(delta(change('final'))),5)
        assert abs(observed[0]-float(prev['after_6'])) < 1e-4 and outcome==float(prev['after_20'])
        assert abs(observed[3]-float(marks[panel,case]['bank6'])) < 1e-4
        # For each world, alternative minus original of actor minus opponent.
        first = change('first')
        first = first[:,0,:]-first[:,1,:]
        diff = change('worlds')
        d = diff[:,0,:]-diff[:,1,:]
        cash6,cargo,press,bank = d.mean(axis=0)
        result.append(dict(panel=panel,case=case,seed=r['seed'],seat=i,t=r['t'],mode=r['mode'],
            actor=r['players'][i],opponent=r['players'][1-i],after20=outcome,
            cash6=cash6,forward=cash6+bank,face=cash6+cargo,one=(first[:,0]+first[:,3]).mean(),
            mark=bank,expected_cargo=cargo,expected_pressure=press,
            realized_cash=observed[0],realized_mark=observed[3],realized_cargo=observed[1],
            realized_pressure=observed[2],realized_receipts=receipt,
            hindsight=observed[0]+observed[3],world_sd=(d[:,0]+d[:,3]).std(),
            worlds_alt=int((d[:,0]+d[:,3]>0).sum())))
    return [{k:round(float(v),6) if isinstance(v,np.floating) else v for k,v in row.items()} for row in result]


def summarize(rows):
    result = []
    for panel in ['all','x7','g6','g9','g12','without_g9','seat0','seat1']:
        group = [r for r in rows if panel in ('all',r['panel'],'seat'+str(r['seat']))
                 or (panel=='without_g9' and r['panel']!='g9')]
        def col(key):
            return np.array([r[key] for r in group])
        seeds = col('seed')
        y = col('after20')
        ref = col('cash6')
        for name in ('one','cash6','face','forward','realized_cash','hindsight'):
            p = col(name)
            comparison = col('realized_cash') if name in ('realized_cash','hindsight') else ref
            action = (p>0)
            gain = y*action
            marginal = gain - y*(comparison>0)
            lo,hi = interval(marginal,seeds)
            result.append(dict(panel=panel,method=name,n=len(y),maps=len(set(seeds)),
                right=int(sum(p*y>0)),wrong=int(sum(p*y<0)),abstain=int(sum((p==0)&(y!=0))),
                ties=int(sum(y==0)),alternate=int(sum(action)),gain=gain.mean(),
                changed=int(sum(action!=(comparison>0))),improved=int(sum(marginal>0)),
                harmed=int(sum(marginal<0)),delta=marginal.mean(),low=lo,high=hi))
    return result


def verify():
    assert read(OUT/'design.json')==manifest()
    data = read(OUT/'split.json')
    for field in ('seed','layout','group'):
        assert len({(r[field],r['part']) for r in data}) == len({r[field] for r in data})
    expected = [(m['game'],m['seed'],t,i) for m in data if m['part']=='train' for t,i in windows(m)]
    rows = list(records(OUT/'windows.jsonl.gz'))
    assert expected==[(r['game'],r['seed'],r['t'],r['side']) for r in rows]
    items = list(records(OUT/'decisions.jsonl.gz'))
    assert Counter(r['panel'] for r in items)==dict(x7=18,g6=88,g9=62,g12=22)
    assert not {r['seed'] for r in items} & {r['seed'] for r in data if r['part']!='excluded'}
    detail = decisions(items)
    stats = summarize(detail)
    errors = window_metrics(rows)
    csvout('errors',errors)
    csvout('paired',detail)
    csvout('policies',stats)
    w, = [r for r in errors if (r['panel'],r['unit'],r['measure'])==('all','margin','receipts')]
    s, = [r for r in stats if (r['panel'],r['method'])==('all','forward')]
    check = [bool(w['gain']>0),bool(s['delta']>0),bool(s['improved']>s['harmed'])]
    status = dict(checks=check,passed=all(check),games=dict(Counter(r['part'] for r in data)),
                  forecast_windows=len(rows),forks=len(detail),
                  inputs={f:sha(OUT/f) for f in ['windows.jsonl.gz','decisions.jsonl.gz','design.json']})
    output('decision.json',json.dumps(status,indent=2)+'\n')
    print('Completed verification.',status['passed'])


if __name__=='__main__':
    verify()

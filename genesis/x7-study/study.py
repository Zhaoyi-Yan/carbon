"""Descriptive checks, with separate panels and no fitted weights."""
from core import *
from statistics import mean, median
from collections import defaultdict

def avg(a):
    return round(mean(a),3) if a else None


def med(a):
    return round(median(a),3) if a else None


def rate(pairs):
    # Preserve both the unweighted frequency and each distinct seed's equal weight.
    by=defaultdict(list)
    for g,success in pairs:
        by[g['seed']].append(int(success))
    return dict(hits=sum(sum(v) for v in by.values()),n=len(pairs),seeds=len(by),
                map_rate=avg([mean(v) for v in by.values()]))


def at(g,t,i):
    return g['points'][str(min(g['turns'],t))][i]


def winner_stats(games,t,band=None):
    rows=[g for g in games if g['turns']>t and g['winner'] is not None and
          (band is None or abs(at(g,t,0)['cash']-at(g,t,1)['cash'])<=band)]
    scores={}
    for field in ['cash','cargo','cash_plus_cargo','workers','trees','life','bank','tree','pressure','close']:
        def sign(p):
            if field=='cash_plus_cargo':
                return p['cash']+p['cargo']
            return -p[field] if field=='pressure' else p[field]
        pairs=[]
        for g in rows:
            a,b=[sign(at(g,t,i)) for i in (0,1)]
            if a!=b:
                pairs.append((g,g['winner']==int(b>a)))
        scores[field]=rate(pairs)
    return dict(available=len(rows),**scores)


def teams(rows,t):
    # Follow the originally chosen side, even if the score changes sign.
    result=dict(won=rate([(g,g['winner']==i) for g,i in rows]))
    def gap(g,i,k,t):
        return at(g,t,i)[k]-at(g,t,1-i)[k]
    result['lead']=med([gap(g,i,'cash',t) for g,i in rows])
    result['end_before_50']=sum(g['turns']<t+50 for g,i in rows)
    result['leading_after_50']=rate([(g,gap(g,i,'cash',t+50)>0) for g,i in rows])
    for key in ('cash','tree','bank','hire','cargo','worker_time','tree_time'):
        q=[gap(g,i,key,t+50)-gap(g,i,key,t) for g,i in rows]
        result[key]=dict(mean=avg(q),median=med(q))
    return result


def trajectories(games,t):
    bins=defaultdict(list)
    for g in games:
        if g['turns']<=t or g['winner'] is None:
            continue
        sides=g['points'][str(t)]
        if sides[0]['cash']==sides[1]['cash']:
            continue
        i=int(sides[1]['cash']>sides[0]['cash'])
        a,b=sides[i],sides[1-i]
        name=('both' if a['workers']>b['workers'] and a['life']>b['life'] else
              'neither' if a['workers']<b['workers'] and a['life']<b['life'] else 'mixed')
        bins[name].append((g,i))
        if a['cash']-b['cash']<=100:
            bins['near_'+name].append((g,i))
        bins['ahead_life' if a['life']>b['life'] else 'behind_life' if a['life']<b['life'] else 'equal_life'].append((g,i))
        bins['caught' if g['winner']!=i else 'kept'].append((g,i))
    return {k:teams(rows,t) for k,rows in bins.items()}


def crisis(games):
    bins=defaultdict(list)
    for g in games:
        for i,t in enumerate(g['crises']):
            if t is None:
                continue
            p=at(g,t,i)
            assert 30<=t<=150 and not p['trees'] and p['workers'] and p['cash']<20
            n=p['pressure']
            key='open' if not n else 'one' if n==1 else 'two'
            for group in ['all',key,'any' if n else 'none',
                          ('later' if t>=60 else 'early')+('_marked' if n else '_open'),
                          ('loaded' if p['cargo']>=100 else 'light')+('_marked' if n else '_open')]:
                bins[group].append((g,i,t))
    result={}
    for key,group in bins.items():
        report=dict(won=rate([(g,g['winner']==i) for g,i,t in group]),
                    median={k:med([at(g,t,i)[k] for g,i,t in group]) for k in ['workers','cash','cargo','close','no_bank']},
                    median_t=med([t for g,i,t in group]))
        for d in (10,20,30,50):
            moves=[]
            recovered=[]
            for g,i,t in group:
                b=at(g,t+d,i)
                moves.append((g,b['bank']-at(g,t,i)['bank']>=20))
                recovered.append((g,b['trees']>0 or b['cash']>=20))
            report[str(d)]=dict(bank20=rate(moves),recovered=rate(recovered))
        result[key]=report
    return result


def matched_cases(games):
    result={}
    for g in games:
        if g['seed']!=SEED:
            continue
        i=g['source']['players'].index('X7')
        view={}
        for t in [35,40,50,55,63,64,76,77,83,85,100,124]:
            a,b=[at(g,t,j) for j in [i,1-i]]
            view[t]=dict(x=a,opp=b)
        marks={}
        for lo,hi in [(40,55),(55,100),(40,100)]:
            p,q=[at(g,lo,j) for j in [i,1-i]]
            x,y=[at(g,hi,j) for j in [i,1-i]]
            changes={k:round((x[k]-y[k])-(p[k]-q[k]),3) for k in ['bank','hire','tree','cash']}
            assert abs(changes['bank']+changes['tree']-changes['hire']-changes['cash'])<.01
            marks[str(lo)+'-'+str(hi)]=changes
        frames=[at(g,t,i) for t in range(56,101)]
        result[i]=dict(moments=view,periods=marks,pressure=Counter(p['pressure'] for p in frames),
                       dry=sum(p['trees']==0 and p['cash']<20 for p in frames))
    assert len(result)==2
    return result


def case_report(data):
    result={}
    for group in ['public','holdout','earlier']:
        all_rows=[g for g in data if g['split']==group]
        rows=[g for g in all_rows if 'excluded' not in g and g['seed']!=SEED]
        close=[g for g in rows if g['turns']>50 and g['winner'] is not None and
               abs(at(g,50,0)['cash']-at(g,50,1)['cash'])<=100 and
               at(g,50,0)['workers']!=at(g,50,1)['workers']]
        aligned={k:rate([(g,at(g,50,g['winner'])[k]>at(g,50,1-g['winner'])[k]) for g in close])
                 for k in ('workers','cash','life')}
        result[group]=dict(close_unequal_workers=aligned,raw=len(all_rows),forfeits=sum('excluded' in g for g in all_rows),included=len(rows),
                           seeds=len(set(g['seed'] for g in rows)),early=sum(g['turns']<299 for g in rows),
                           landmarks={t:winner_stats(rows,t) for t in [50,100,150,200,250]},
                           near={t:winner_stats(rows,t,100) for t in [50,100,150]},
                           transitions={t:trajectories(rows,t) for t in [50,100]},stress=crisis(rows))
    return dict(cohorts=result,focus=matched_cases(data))


if __name__=='__main__':
    folder=Path(sys.argv[1])
    results=case_report(list(records(folder/'landmarks.jsonl.gz')))
    if '--verify' in sys.argv:
        assert read(folder/'study.json')==json.loads(json.dumps(results))
    else:
        write(folder/'study.json',results)
    for key,group in results['cohorts'].items():
        print(key,'lead50+50')
        for field in ('both','neither','near_both','near_neither','ahead_life','behind_life','caught','kept'):
            if field not in group['transitions'][50]:
                continue
            a=group['transitions'][50][field]
            print(field,a['won']['hits'],a['won']['n'],a['won']['map_rate'],a['lead'],
                  *(round(a[k]['mean']) for k in ['cash','tree','bank','hire']),a['end_before_50'])
        for tag in ('open','any','early_marked','early_open','loaded_marked','loaded_open'):
            if tag not in group['stress']:
                continue
            v=group['stress'][tag]
            print(tag,v['won']['n'],v['20']['recovered']['hits'],v['20']['bank20']['hits'],v['won']['hits'])
    for k,v in results['focus'].items():
        print(k,v['pressure'],v['dry'],v['periods']['55-100'])

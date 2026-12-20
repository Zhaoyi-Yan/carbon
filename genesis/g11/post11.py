"""Compare isolated searches, then measure return behavior from the closed G6 vs G11 batch."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from common11 import *
import diagnose11 as d


def key(r):
    return (r['source'],r['seed'],r['side'],r['t'])


def clear(r):
    i=r['chosen']
    if i==-1:return None
    choices=r['choices']
    j=max(range(len(choices)),key=lambda k:choices[k]['cash'][1])
    early,late=[a-b for a,b in zip(choices[j]['cash'],choices[i]['cash'])]
    return j if early>0 and late>=100 else None


def classify(r,j):
    choice=r['choices'][j]
    if choice['stage']!='final':
        return choice['stage']
    x=choice['rank']
    if x is None:
        return 'first_search_only'
    if x['score']<=0:
        if x['score']-x['prior']>0:return 'prior_flips'
        return 'value_nonpositive'
    if x['score']<=x['threshold']:return 'below_threshold'
    return 'outscored'


def report(out):
    old=[r for r in readlog(out/'probes.jsonl.gz') if 'choices' in r]
    a,b=[readlog(out/(k+'-trace.jsonl.gz')) for k in ('g6','g11')]
    results=Counter()
    stages={'G6':Counter(),'G11':Counter()}
    moves=Counter()
    overlap=Counter()
    cases=[]
    for ref,x,y in zip(old,a,b,strict=True):
        assert key(ref)==key(x)==key(y) and ref['chosen']==x['chosen']
        for base,cur,new in zip(ref['choices'],x['choices'],y['choices'],strict=True):
            assert all(cur[k]==v for k,v in base.items()) and base['cash']==new['cash']
        assert x['root_win']==y['root_win']
        results['positions']+=1
        results['changed']+=x['picked']!=y['picked']
        results['task_available']+=y['tasks']>0
        results['task_chosen']+=y['task_selected']
        if x['chosen']>=0:
            if x['picked']==y['picked']:
                overlap['unchanged']+=1
            elif y['chosen']<0:
                overlap['unknown']+=1
            else:
                cash_x,cash_y=(r['choices'][r['chosen']]['cash'] for r in (x,y))
                delta=[a-b for a,b in zip(cash_y,cash_x)]
                overlap['better' if delta[1]>0 else 'worse' if delta[1]<0 else 'tie']+=1
                overlap['clear_up']+=delta[0]>0 and delta[1]>=100
                overlap['clear_down']+=delta[0]<0 and delta[1]<=-100
        j=clear(ref)
        if j is None: continue
        before,after=x['choices'][j],y['choices'][j]
        stages['G6'][classify(x,j)]+=1
        stages['G11'][classify(y,j)]+=1
        moves[before['stage']+'->'+after['stage']]+=1
        results['clear_cases']+=1
        results['hits_via_new_tasks']+=j==y['chosen'] and y['task_selected']
        results['clear_changed']+=x['picked']!=y['picked']
        results['clear_unpriced']+=y['chosen']==-1
        cases.append(dict(point=key(x),g6=x['chosen'],g11=y['chosen'],best=j,
                          before=classify(x,j),after=classify(y,j)))
    continuity={}
    for side in ('G6','G11'):
        log=readlog(out/(side.lower()+'-events.jsonl.gz'))
        assert all(r['source']=='observed' for r in log)
        continuity[side]=d.summarize(log)['expected_return']
        groups={}
        for low,high in ((2,3),(4,5),(6,99)):
            subset=[r for r in log if r['predicted'] and low<=r['distance']<=high]
            groups[str(low)]=dict(n=len(subset),pauses=sum(not r['actual'] for r in subset),
                                  paid=sum(r['event']=='bank' for r in subset))
        continuity[side]['distance_groups']=groups
    ledger=json.loads((out/'economy.json').read_bytes())['rows']
    cash_intervals={}
    for opponent in ('G4','G6'):
        rs=[r for r in ledger if r['opponent']==opponent]
        assert all(a['seed']==b['seed'] and (a['seat'],b['seat'])==(0,1)
                   for a,b in zip(rs[::2],rs[1::2],strict=True))
        maps=np.random.default_rng(301123).integers(0,len(rs)//2,(30000,len(rs)//2))
        cash_intervals[opponent]={}
        for k in ('net','bank','delta'):
            margins=np.array([r['periods']['0-299'][k] for r in rs]).reshape(-1,2).mean(1)
            interval=np.quantile(margins[maps].mean(1),[.025,.975])
            cash_intervals[opponent][k]=dict(positive_maps=int(sum(margins>0)),ci95=np.round(interval,2).tolist())
    return dict(counts=results,overlap=overlap,bottlenecks=stages,changes=moves,
                continuity=continuity,cash_intervals=cash_intervals,examples=cases)


def generate(out,base):
    candidate=json.loads((out/'schedule.json').read_bytes())['candidate']['sha256']
    logs=readlog(out/'actions.jsonl.gz')
    assert len(logs)==80
    games=[r for r in logs if {p['sha256'] for p in r['players']}=={G6,candidate}]
    assert len(games)==40 and all(g['turns']==299 for g in games)
    jobs=[j for j in d.sources() if j[0]!='observed']
    for tag,file,sha in [('g6',base,None),('g11',out/'Genesis-G11.py',candidate)]:
        with ProcessPoolExecutor(6,initializer=d.init,initargs=(file,sha,True)) as pool:
            packed(out/(tag+'-trace.jsonl.gz'),[r for batch in pool.map(d.task,jobs) for r in batch])
    # Use the SAME unmodified reference predictor on each side's actual observed history.
    with ProcessPoolExecutor(6,initializer=d.init,initargs=(base,)) as pool:
        for k,sha in (('g6',G6),('g11',candidate)):
            obs=[('observed',g,int(g['players'][1]['sha256']==sha),{}) for g in games]
            packed(out/(k+'-events.jsonl.gz'),[r for batch in pool.map(d.task,obs) for r in batch])


if __name__=='__main__':
    out=Path(sys.argv[1])
    if '--verify' in sys.argv:
        assert json.loads(json.dumps(report(out)))==json.loads((out/'comparison.json').read_bytes())
    else:
        generate(out,Path(sys.argv[2]))
        result=report(out)
        write(out/'comparison.json',result)
        print({k:v for k,v in result.items() if k!='examples'})

"""Audit each side's delivery gaps, depot pressure and revenue after the closed batch."""
from common14 import *
from outcomes12 import replay,init,ci,count
from study import period
from complete14 import logs as paired_logs


def review(task):
    # Use the same 101-220 inclusive interval as the leaderboard review.
    game,hero=task
    result=replay(task)
    seat=result['seat']
    st,env=benchmark.new_game(game['seed'],300)
    rows=[[dict(observation=st[0].observation),{}]]
    for orders,cash in game['actions_and_post_cash']:
        assert advance(st,env,orders)==cash
        rows.append([dict(action=orders[0],observation=st[0].observation),dict(action=orders[1])])
    seq,_,_=account(rows,env.configuration)
    x,y=(period(seq[i],100,220) for i in (seat,1-seat))
    result['mid']={k:round(x[k]-y[k],3) for k in
                   ('delta','bank','trips','net','hiring','dead_heavy')}
    assert abs(result['mid']['delta']-diff(game['actions_and_post_cash'][219][1],seat)
               +diff(game['actions_and_post_cash'][99][1],seat))<.01
    return result


def paired(folder):
    table=json.loads((folder/'forks.json').read_bytes())['rows']
    paths=defaultdict(list)
    for g in readlog(folder/'forks.jsonl.gz'):
        if g['root']['group']!='crisis':paths[g['arm']].append(g)
    contrasts={}
    for arm,base in [('G13','G12'),('fixed_score','G12'),('free_pruning','fixed_score'),
                     ('core','free_pruning'),('core','G12'),('unified','core'),('unified','G12')]:
        rows=[(a,b) for a,b in zip(table[arm],table[base],strict=True) if a['group']!='crisis']
        effect={k:ci([(a['key'][0],a[k]-b[k]) for a,b in rows])
                for k in ('margin10','margin20','margin40','net40','own','enemy')}
        # Only the first differing action is directly comparable; later states can diverge.
        first=[]
        for a,b in zip(paths[arm],paths[base],strict=True):
            assert a['root']==b['root']
            s=a['root']['key'][1]
            for i,(r,t) in enumerate(zip(a['log'],b['log'],strict=True),1):
                if r[0][s]!=t[0][s]:
                    assert r[0][1-s]==t[0][1-s]
                    first.append(i)
                    break
                assert r==t
        effect['changed']=len(first)
        effect['first_turn']=first.count(1)
        contrasts[arm+'-'+base]=effect
    return contrasts


def stats(rows,folder):
    report={}
    supplement=folder/'supplement.json'
    seeds=json.loads(supplement.read_bytes())['maps'] if supplement.exists() else MAPS14
    econ=json.loads((folder/'economy.json').read_bytes())['rows']
    for opp in ('G4','G6'):
        games=[g for g in rows if g['opponent']==opp]
        assert [(g['seed'],g['seat']) for g in games]==[(n,s) for n in seeds for s in (0,1)]
        group={}
        for i,label in enumerate(('G14',opp)):
            group[label]=count([z for g in games for z in g['trips'][g['seat']^i]])
            droughts=[(g['seed'],g['seat'],g['drought'][g['seat']^i]) for g in games]
            longest=max(droughts,key=lambda r:r[2]['duration'])
            group[label]['gaps']={str(t):sum(z['duration']>=t for _,_,z in droughts) for t in (20,30,50,100)}
            group[label]['gap_mean']=round(mean(z['duration'] for _,_,z in droughts),2)
            group[label]['worst']=list(longest)
        group['early']={k:ci([(g['seed'],g['early'][g['seat']][k]-g['early'][1-g['seat']][k])
                              for g in games]) for k in ('cash','work','first','bank')}
        group['full']={k:ci([(r['seed'],r['periods']['0-299'][k]) for r in econ if r['opponent']==opp])
                         for k in ('delta','bank','net','hiring')}
        group['mid']={k:ci([(g['seed'],g['mid'][k]) for g in games])
                      for k in ('delta','bank','trips','net','hiring','dead_heavy')}
        group['long_deposit']=ci([(g['seed'],count(g['trips'][g['seat']])['total']-
                                      count(g['trips'][1-g['seat']])['total']) for g in games])
        report[opp]=group
    report['paired']=paired(folder)
    return report


if __name__=='__main__':
    folder,base=map(Path,sys.argv[1:3])
    hero=json.loads((folder/'schedule.json').read_bytes())['candidate']['sha256']
    logs=paired_logs(folder) if (folder/'supplement.json').exists() else readlog(folder/'actions.jsonl.gz')
    assert len(logs)==80
    with ProcessPoolExecutor(5,initializer=init,initargs=(base,)) as pool:
        rows=list(pool.map(review,[(g,hero) for g in logs]))
    summary=stats(rows,folder)
    if '--verify' in sys.argv:
        assert readlog(folder/'journeys.jsonl.gz')==rows
        assert summary==json.loads((folder/'journeys.json').read_bytes())
    else:
        packed(folder/'journeys.jsonl.gz',rows)
        write(folder/'journeys.json',summary)
        print('Verified delivery windows on both seats of all 80 logs.')

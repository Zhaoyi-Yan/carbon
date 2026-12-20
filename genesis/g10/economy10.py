"""Replay finished action logs and separate absorption, investment and deliveries."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from common10 import *
from zerosum_env.envs.carbon import carbon
from study import period

def ledger(task):
    game,hero=task
    seat=int(game['players'][1]['sha256']==hero)
    opp=next(k for k,h in HASH.items() if h==game['players'][1-seat]['sha256'])
    st,env=benchmark.new_game(game['seed'],300)
    rows=[[dict(observation=st[0].observation),{}]]
    for orders,cash in game['actions_and_post_cash']:
        for i in (0,1):
            st[i].action=orders[i]
        carbon.compute_next_board(st,env)
        assert cash==[p[0] for p in st[0].observation.players]
        rows.append([dict(action=orders[0],observation=st[0].observation),dict(action=orders[1])])
    seq,events,shared=account(rows,env.configuration)
    report={}
    for start,end in ((0,100),(100,225),(225,299),(0,299)):
        a,b=[period(seq[i],start,end) for i in (seat,1-seat)]
        fields='delta bank trips net gross ground siphon plant seize plant_spend seize_spend hiring dead_heavy captured lost trees planters other'.split()
        report[f'{start}-{end}']={k:round(a[k]-b[k],3) for k in fields}
    return dict(seed=game['seed'],seat=seat,opponent=opp,periods=report,
        residual=max(abs(a['other']) for player in seq for a in player[1:]))


def compute(folder):
    candidate=json.loads((folder/'schedule.json').read_bytes())['candidate']['sha256']
    logs=readlog(folder/'actions.jsonl.gz')
    assert len(logs)==80 and all(r['status']=='completed' and r['turns']==299 for r in logs)
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map(ledger,[(r,candidate) for r in logs]))
    groups=defaultdict(list)
    for r in rows:
        for tag in (r['opponent'],r['opponent']+'-'+str(r['seat'])):
            groups[tag].append(r)
    summaries={tag:{t:{k:round(mean(r['periods'][t][k] for r in rs),3) for k in fields}
                   for t,fields in rs[0]['periods'].items()} for tag,rs in groups.items()}
    return dict(groups=summaries,rows=rows,max_residual=max(r['residual'] for r in rows))


if __name__=='__main__':
    d=Path(sys.argv[1])
    r=compute(d)
    if '--verify' in sys.argv:
        assert r==json.loads((d/'economy.json').read_bytes())
    else:
        write(d/'economy.json',r)
    print('Max cash residual',round(r['max_residual'],4))

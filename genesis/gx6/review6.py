"""Reconstruct the cash ledgers from the move logs, including every elimination."""
from series6 import *
from analyze import STEP, MOVES
from zerosum_env.envs.carbon import carbon
from source6 import benchmark
from concurrent.futures import ProcessPoolExecutor
import gzip
from collections import Counter
from statistics import mean, median


def replay(game):
    st, env = benchmark.new_game(game['seed'],300)
    cfg = env.configuration
    seat = [p['name'] for p in game['players']].index('X6')
    opponent = game['players'][1-seat]['name']
    ledger = [Counter(),Counter()]
    checkpoints = {}
    for step,(orders, money) in enumerate(game['actions_and_post_cash'],1):
        before = st[0].observation.players
        homes = {p:i for i,pl in enumerate(before) for p in pl[1].values()}
        live = {q:i for i,pl in enumerate(before) for q,age in pl[3].values() if age<cfg.treeLifespan}
        market = cfg.plantCost + cfg.plantCostInflationRatio * cfg.plantCostInflationBase**len(live)
        for i, pl in enumerate(before):
            st[i].action = orders[i]
            for uid,(pos,c,k) in pl[2].items():
                q = int(STEP[pos,MOVES.index(orders[i].get(uid,''))])
                if k=='COLLECTOR' and q in homes and c>0:
                    ledger[homes[q]]['bank'] += c
                    ledger[homes[q]]['arrivals'] += 1
            cash, count = pl[0],len(pl[2])
            for uid in pl[1]:
                if uid in orders[i] and cash>=30 and count<10:
                    cash -= 30
                    ledger[i]['hire'] += 30
                    count += 1
        carbon.compute_next_board(st,env)
        now = st[0].observation.players
        assert [v[0] for v in now]==money
        for i,pl in enumerate(now):
            v = ledger[i]
            price = cfg.plantCost if len(before[i][3])<=cfg.playerTreeProtectiveNumber else market
            for pos,age in pl[3].values():
                if age==1:
                    v['plant'] += 1
                    v['invest'] += price
                elif live[pos] != i:
                    v['seize'] += 1
                    v['invest'] += cfg.seizeCost
            v['tree_turns'] += len(pl[3])
            v['tree_net'] = pl[0]-80+v['hire']-v['bank']
            v['gross_estimate'] = v['tree_net']+v['invest']
            v['cash'] = pl[0]
            v['cargo'] = sum(c for _,c,_ in pl[2].values())
        if step in (100,250,game['turns']):
            keys = ('cash','cargo','arrivals','bank','hire','tree_net','tree_turns','plant','seize','invest','gross_estimate')
            checkpoints[str(step)] = [{k:round(ledger[i][k],5) for k in keys} for i in (seat,1-seat)]
    assert (step==299 or all(p.status=='DONE' for p in st)) and game['status']=='completed'
    result = dict(seed=game['seed'], seat=seat, opponent=opponent, win=seat==game['winner'],
                  steps=step, checkpoints=checkpoints)
    if step<299:
        loser = 1-game['winner']
        funds,bases,workers,trees = now[loser]
        assert not workers and not trees and funds < min(cfg.recCollectorCost, cfg.recPlanterCost)
        result['eliminated'] = dict(name=game['players'][loser]['name'], cash=funds, workers=len(workers),
                                    trees=len(trees), bases=len(bases))
    return result


def summarize(rows):
    periods = {}
    for a,b in ((0,100),(100,250),(250,299),(0,299)):
        def gain(row, k):
            def gap(t):
                if not t:
                    return 0.
                x,y = row['checkpoints'][str(t)]
                return x[k]-y[k]
            return gap(b)-gap(a)
        period = {}
        for key in rows[0]['checkpoints']['299'][0]:
            vs = [gain(r,key) for r in rows]
            period[key] = dict(mean=round(mean(vs),3), median=round(median(vs),3),
                               positive=sum(x>.001 for x in vs), negative=sum(x<-.001 for x in vs))
        periods[f'{a}-{b}'] = period
    return periods


def run(folder):
    d = read(folder/'results.json')
    logs = [json.loads(x) for x in gzip.open(folder/'holdout.jsonl.gz')]
    assert len(logs)==40
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(replay,logs))
    out = {}
    for foe in TEST:
        panel = d['holdout'][foe]
        all_rows = [r for r in rows if r['opponent']==foe]
        counted = []
        for r,v in zip(all_rows, panel['rows'],strict=True):
            assert (r['seed'],r['seat'],r['win'])==(v['seed'],v['seat'],v['win'])
            for t, (x,y) in r['checkpoints'].items():
                for k in ('bank','tree_net'):
                    old = v['checkpoints'][t]['trees_net' if k=='tree_net' else k]
                    assert abs(x[k]-y[k]-old)<.001
            if v['counted']:
                counted.append(r)
        out[foe] = dict(played=len(all_rows),wins=sum(r['win'] for r in all_rows),
                        paired=len(counted),periods=summarize(counted),
                        early=[r for r in all_rows if r['steps']<299])
    return dict(groups=out, games=rows)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    result=run(folder)
    if '--verify' in sys.argv:
        assert read(folder/'review.json')==result
    else:
        save(folder/'review.json',result)
    print('Verified every cash event and early finish.')

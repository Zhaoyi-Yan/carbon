"""Identify which tree holdings generated the 101-250 ledger gap in X6 vs Tingchao."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, median
from pathlib import Path
import gzip
import json
import sys

from source6 import HERE, read, save, benchmark
from zerosum_env.envs.carbon import carbon

DATA = HERE / 'evidence'


def dissect(pair):
    match, earlier = pair
    seat = earlier['seat']
    assert match['players'][seat]['name']=='X6'
    assert match['seed']==earlier['seed'] and earlier['steps']==299
    st, env = benchmark.new_game(match['seed'],300)
    cfg=env.configuration
    assert cfg.treeLifespan==50
    side = [Counter(),Counter()]
    spells = {}
    for t,(orders,money) in enumerate(match['actions_and_post_cash'],1):
        before = st[0].observation.players
        for i in range(2):
            st[i].action = orders[i]
        carbon.compute_next_board(st,env)
        board=st[0].observation
        assert [p[0] for p in board.players]==money
        if t<100:
            continue
        active = sum(age<cfg.treeLifespan for p in before for _,age in p[3].values())
        market = cfg.plantCost+cfg.plantCostInflationRatio*cfg.plantCostInflationBase**active
        for i,p in enumerate(board.players):
            v=side[i]
            fee = cfg.plantCost if len(before[i][3])<=cfg.playerTreeProtectiveNumber else market
            if t==100:
                v['at_100']=len(p[3])
            for tid,(cell,age) in p[3].items():
                if t==100 or tid not in before[i][3]:
                    source='old' if t==100 else ('plant' if age==1 else 'take')
                    spells[tid]=(source,t)
                    if 100<t<=250:
                        price=fee if source=='plant' else cfg.seizeCost
                        v[source+'_count']+=1
                        v[source+'_cost']+=price
                        v[source+'_net']-=price
                        v[source+'_through_end']-=price
                source,start=spells[tid]
                if t==100 or start>250:
                    continue
                gross=board.trees[tid][1]
                if t<=250:
                    v[source+'_net']+=gross
                    v[source+'_turns']+=1
                v[source+'_through_end']+=gross
    # Tree absorption is credited to the current holder. A transfer ends
    # their income stream. Direct collision credits and rounding stay separate.
    for j,idx in enumerate((seat,1-seat)):
        v=side[idx]
        def change(k):
            return earlier['checkpoints']['250'][j][k]-earlier['checkpoints']['100'][j][k]
        assert change('plant')==v['plant_count'] and change('seize')==v['take_count']
        assert abs(change('invest')-v['plant_cost']-v['take_cost'])<.001
        assert change('tree_turns')==sum(v[k+'_turns'] for k in ('old','plant','take'))
        v['net']=change('tree_net')
        v['other']=v['net']-sum(v[k+'_net'] for k in ('old','plant','take'))
        v['bank']=change('bank')
        v['cash']=change('cash')
    keys = sorted(set(side[0])|set(side[1]))
    return dict(seed=match['seed'],seat=seat,win=earlier['win'],
                sides=[{k:round(side[i][k],5) for k in keys} for i in (seat,1-seat)])


def summarize(rows):
    out={}
    for key in sorted(set().union(*(r['sides'][0].keys() for r in rows))):
        x,k=([r['sides'][j].get(key,0) for r in rows] for j in (0,1))
        d=[a-b for a,b in zip(x,k)]
        out[key]=dict(X6=round(mean(x),2),K=round(mean(k),2),mean=round(mean(d),2),
                      median=round(median(d),2),negative=sum(z<-.001 for z in d))
    return out


if __name__=='__main__':
    games=[json.loads(line) for line in gzip.open(DATA/'holdout.jsonl.gz')]
    review=read(DATA/'review.json')['games']
    jobs=[(m,g) for m,g in zip(games,review,strict=True) if g['opponent']=='Tingchao']
    assert len(jobs)==20
    with ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(dissect,jobs))
    result=dict(all_games=summarize(rows),losses=summarize([r for r in rows if not r['win']]),games=rows)
    save(Path(sys.argv[1]),result)
    for k,v in result['all_games'].items():
        print(k,v,'losses',result['losses'][k]['mean'])

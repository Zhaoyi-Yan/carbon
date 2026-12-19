"""Reconstruct the default Carbon rules' signed cash flows from verified traces."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from statistics import mean
import sys
from dataset import HERE
from review import dump
from batch_report import V2
import benchmark
benchmark.limit_math_threads()
benchmark.configure_engine()
from zerosum_env.envs.carbon import carbon


def target(p,a):
    if a=='UP':
        return (p-15)%225
    if a=='DOWN':
        return (p+15)%225
    if a=='LEFT':
        return p//15*15+(p-1)%15
    if a=='RIGHT':
        return p//15*15+(p+1)%15
    return p


def audit(g):
    me=int(g['players'][1]['sha256']==V2)
    state,env=benchmark.new_game(g['seed'],300)
    c=env.configuration
    assert (c.size,c.moveCost,c.smeltCost,c.recCollectorIncreaseCost,c.recPlanterIncreaseCost)==(15,0,0,0,0)
    total=[Counter(),Counter()]
    record={}
    for t,(actions,expected) in enumerate(g['actions_and_post_cash'],1):
        before=state[0].observation.players
        active={p:i for i,team in enumerate(before) for p,age in team[3].values() if age<c.treeLifespan}
        prices=c.plantCost+c.plantCostInflationRatio*c.plantCostInflationBase**len(active)
        bases={p:i for i,team in enumerate(before) for p in team[1].values()}
        entries=defaultdict(list)
        flows=[Counter(),Counter()]
        for i,(cash,depots,workers,trees) in enumerate(before):
            a=actions[i]
            state[i].action=a
            count=len(workers)
            for bid,p in depots.items():
                cmd=a.get(bid)
                cost=c.recCollectorCost if cmd=='RECCOLLECTOR' else c.recPlanterCost
                if cmd and count<c.workerLimit and cash>=cost:
                    count+=1
                    cash-=cost
                    flows[i]['hires']-=cost
                    if cmd=='RECCOLLECTOR':
                        entries[p].append(0.)
            for wid,(p,w,kind) in workers.items():
                if kind=='COLLECTOR':
                    entries[target(p,a.get(wid))].append(w)
        # The unique lightest collector takes all cargo before deposit. A tie
        # pays the tree or base owner at the collision site, if any.
        for q,loads in entries.items():
            if q in bases:
                flows[bases[q]]['bank']+=sum(loads)
            elif q in active and loads.count(min(loads))>1:
                flows[active[q]]['tree_collision']+=sum(loads)
        carbon.compute_next_board(state,env)
        obs=state[0].observation
        assert expected==[p[0] for p in obs.players]
        for i,team in enumerate(obs.players):
            price=c.plantCost if len(before[i][3])<=c.playerTreeProtectiveNumber else prices
            f=flows[i]
            for tid in team[3]:
                if tid not in before[i][3]:
                    if tid in before[1-i][3]:
                        f['seize']-=c.seizeCost
                    else:
                        f['plant']-=price
                if tid in obs.trees:
                    f['absorb']+=obs.trees[tid][1]
            error=expected[i]-before[i][0]-sum(f.values())
            assert abs(error)<.00501,(g['seed'],t,i,error,f)
            f['rounding']=error
            total[i].update(f)
        if t in (50,100,150,190,250,299):
            record[t]={k:round(total[me][k]-total[1-me][k],3) for k in
                       ['bank','absorb','plant','seize','hires','tree_collision','rounding']}
            record[t]['trees_net']=round(sum(record[t][k] for k in ['absorb','plant','seize','tree_collision']),3)
            record[t]['cash']=round(expected[me]-expected[1-me],2)
    return dict(seed=g['seed'],seat=me,flow=record)


if __name__=='__main__':
    games=[json.loads(line) for line in gzip.decompress((HERE/'actions.jsonl.gz').read_bytes()).splitlines()]
    assert len(games)==40 and all(g['turns']==299 and g['status']=='completed' for g in games)
    with ProcessPoolExecutor(max_workers=4) as pool:
        data=list(pool.map(audit,games))
    averages={t:{k:round(mean(g['flow'][t][k] for g in data),2) for k in data[0]['flow'][t]}
              for t in data[0]['flow']}
    dump('ledger.json',dict(average=averages,rows=data))
    print(averages[299])

"""Audit costs, survival and both sources of absorption for trees planted at t=101..250."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip
import json
import csv
import sys
import inspect
import textwrap
from statistics import mean,median
from source6 import HERE, read, save, benchmark
from zerosum_env.envs.carbon import carbon
from zerosum_env.envs.carbon import helpers

GROUND={}


def observer():
    # Observe the engine's existing ground absorption, leaving the computation intact.
    text=textwrap.dedent(inspect.getsource(helpers.Board.next))
    target='board_carbon_reduction[surround_tree_position] += absorbed_co2'
    assert text.count(target)==1
    pos=text.index(target)
    indent=' '*(pos-text.rfind('\n',0,pos)-1)
    code='ground[tree.id]=ground.get(tree.id,0.)+absorbed_co2'
    text=text.replace(target,target+'\n'+indent+code)
    scope=dict(vars(helpers),ground=GROUND)
    exec(text,scope)
    helpers.Board.next=scope['next']


def distance(a,b,size):
    dx=abs(a%size-b%size)
    dy=abs(a//size-b//size)
    return min(dx,size-dx)+min(dy,size-dy)


def trace(item):
    match,name,seat=item
    players=[p['name'] for p in match['players']]
    assert players[seat]==name and players[1-seat]=='Tingchao'
    st,env=benchmark.new_game(match['seed'],300)
    cfg=env.configuration
    out=[]
    living={}
    for t,(orders,money) in enumerate(match['actions_and_post_cash'],1):
        prev=st[0].observation.players
        for j in (0,1):
            st[j].action=orders[j]
        GROUND.clear()
        carbon.compute_next_board(st,env)
        board=st[0].observation
        assert [p[0] for p in board.players]==money
        if t<=100:
            continue
        for tid in list(living):
            b=living[tid]
            side=b['owner']
            if tid not in board.players[side][3]:
                b['taken']=tid in board.players[1-side][3]
                assert b['taken'] or b['held']==cfg.treeLifespan
                del living[tid]
        if t<=250:
            active=sum(age<cfg.treeLifespan for p in prev for pos,age in p[3].values())
            price=cfg.plantCost+cfg.plantCostInflationRatio*cfg.plantCostInflationBase**active
            for i,p in enumerate(board.players):
                cost=cfg.plantCost if len(prev[i][3])<=cfg.playerTreeProtectiveNumber else price
                for tid,(cell,age) in p[3].items():
                    if age!=1:
                        continue
                    # Distances at decision time, before simultaneous motion.
                    def closest(j,kind):
                        return min((distance(cell,q,cfg.size) for q,c,k in prev[j][2].values()
                                    if k==kind),default=99)
                    b=dict(owner=i,step=t,cell=cell,price=cost,held=0,ground=0.,cargo=0.,taken=False,
                           their_planter=closest(1-i,'PLANTER'),our_collector=closest(i,'COLLECTOR'))
                    out.append(b)
                    living[tid]=b
        for tid,b in living.items():
            b['held']+=1
            gross=board.trees[tid][1]
            land=GROUND.get(tid,0.)
            assert gross>=land-1e-7
            b['ground']+=land
            b['cargo']+=gross-land
    assert all(b['held']==50 and b['step']==250 for b in living.values())
    for b in out:
        assert b['taken'] or b['held']==50
        b['net']=b['ground']+b['cargo']-b['price']
        for k in ('price','ground','cargo','net'):
            b[k]=round(b[k],6)
    return dict(name=name,seed=match['seed'],seat=seat,win=seat==match['winner'],trees=out)


def totals(rows):
    def unit(side):
        a=[b for r in rows for b in r['trees'] if (r['seat']==b['owner'])==side]
        p=lambda v:round(mean(v),4)
        turns=sum(b['held']-1 for b in a)
        def group(trees):
            return dict(count=len(trees),early=sum(b['held']<=10 for b in trees),
                        mean_net=p(b['net'] for b in trees) if trees else None)
        return dict(near=group([b for b in a if b['their_planter']<=3]),
                    far=group([b for b in a if b['their_planter']>3]),
                    before_guard=group([b for b in a if b['their_planter']<b['our_collector']]),
                    count=len(a),taken=sum(b['taken'] for b in a),early10=sum(b['held']<=10 for b in a),
                    income_turns=turns,ground_per_turn=round(sum(b['ground'] for b in a)/turns,5),
                    cargo_per_turn=round(sum(b['cargo'] for b in a)/turns,5),
                    profitable=sum(b['net']>0 for b in a),
                    mean_per_tree={k:p(b[k] for b in a) for k in ('price','held','ground','cargo','net')},
                    mean_net_per_game=round(sum(b['net'] for b in a)/len(rows),3))
    return dict(games=len(rows),player=unit(True),opponent=unit(False))


def matches(d):
    folder=HERE.parent/d/'evidence'
    ledger=list(csv.DictReader((folder/'games.csv').open()))
    ids={(int(r['seed']),int(r['seat'])):r['candidate'] for r in ledger
         if r['phase']=='holdout' and r['counted']=='1' and r['opponent']=='Tingchao'}
    with gzip.open(folder/'holdout.jsonl.gz') as stream:
        for line in stream:
            m=json.loads(line)
            pair=[p['name'] for p in m['players']]
            if 'Tingchao' not in pair:
                continue
            seat=1-pair.index('Tingchao')
            k=m['seed'],seat
            if k in ids:
                yield m,ids.pop(k),seat
    assert not ids


if __name__=='__main__':
    jobs=[item for d in ('gx4','gx5','gx6') for item in matches(d)]
    with ProcessPoolExecutor(4,initializer=observer) as pool:
        rows=list(pool.map(trace,jobs))
    by={n:[r for r in rows if r['name']==n] for n in ('E','T','X6')}
    assert [len(v) for v in by.values()]==[30,18,20]
    sums={n:totals(v) for n,v in by.items()}
    oracle=read(Path(sys.argv[1]))['all_games']['plant_through_end']
    for n,k in [('player','X6'),('opponent','K')]:
        assert abs(sums['X6'][n]['mean_net_per_game']-oracle[k])<.006
    save(Path(sys.argv[2]), dict(summary=sums,details=rows))
    print(json.dumps(sums,indent=1))

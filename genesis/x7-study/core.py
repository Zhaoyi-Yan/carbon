"""Reconstruct archived trajectories using the same referee. No policy fitting."""
import gzip
import json
import hashlib
import sys
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'gx7'))
from features7 import benchmark, read, sha
from zerosum_env.envs.carbon import carbon, idgen

PATH=HERE.parent/'gx7'/'evidence'
SEED=1657807754
XHASH=read(PATH/'delivery.json')['sha256']
KHASH=read(PATH/'schedule.json')['entries']['Tingchao']['sha256']


def records(path):
    with gzip.open(path,'rt') as stream:
        for line in stream:
            yield json.loads(line)


def write(path,data):
    if path.is_file():
        assert read(path)==json.loads(json.dumps(data))
    else:
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def lookup():
    ret={}
    for m in records(PATH/'holdout.jsonl.gz'):
        if m['seed']==SEED:
            x=[p['name'] for p in m['players']].index('X7')
            assert m['players'][x]['sha256']==XHASH and m['players'][1-x]['sha256']==KHASH
            ret[x]=m
    assert len(ret)==2
    return ret


def dist(a,b):
    i,j=abs(a//15-b//15),abs(a%15-b%15)
    return min(i,15-i)+min(j,15-j)


def step(q,order):
    row,col=divmod(q,15)
    dr,dc={None:(0,0),'UP':(-1,0),'DOWN':(1,0),'LEFT':(0,-1),'RIGHT':(0,1)}[order]
    return ((row+dr)%15)*15+(col+dc)%15


def begin(seed):
    s,e=benchmark.new_game(seed,300)
    c=e.configuration
    assert c.size==15 and c.recCollectorCost==c.recPlanterCost==30 and c.plantCost==c.seizeCost==20
    assert c.smeltCost==c.moveCost==c.recCollectorIncreaseCost==c.recPlanterIncreaseCost==0
    assert c.playerTreeProtectiveNumber==0 and c.treeLifespan==50
    return s,e,[Counter(),Counter()]


def advance(s,e,ledger,orders,expected=None):
    pre=s[0].observation.players
    for i in (0,1):
        s[i].action=orders[i]
    carbon.compute_next_board(s,e)
    now=s[0].observation.players
    if expected is not None:
        assert [p[0] for p in now]==expected
    account(pre,now,orders,ledger)
    return now


def account(pre,now,orders,ledger):
    home={b:i for i,pl in enumerate(pre) for b in pl[1].values()}
    before=[v.copy() for v in ledger]
    for i,(a,pl) in enumerate(zip(orders,pre)):
        benchmark.validate_actions(a,pl)
        cash,bases,workers,trees=pl
        for uid,(q,c,role) in workers.items():
            if role=='COLLECTOR' and c>0:
                dest=step(q,a.get(uid))
                if dest in home:
                    ledger[home[dest]]['bank']+=c
        n=len(workers)
        for u in bases:
            if u in a and n<10 and cash>=30:
                ledger[i]['hire']+=30
                n+=1
                cash-=30
    for i,(cash,bases,workers,trees) in enumerate(now):
        v=ledger[i]
        # Remaining cash change after paid recruitment and credited deliveries.
        v['tree']=cash-80+v['hire']-v['bank']
        v['plant']+=sum(age==1 for q,age in trees.values())
        v['seize']+=sum(age>1 and t not in pre[i][3] for t,(q,age) in trees.items())
        v['lost_tree']+=sum(k in now[1-i][3] for k in pre[i][3])
        v['expired']+=sum(age>=50 for q,age in pre[i][3].values())
        v['no_bank']=0 if v['bank']>before[i]['bank'] else before[i]['no_bank']+1
        v['dry']+=int(cash<20 and not trees)
        v['no_tree']+=int(not trees)
        v['worker_time']+=len(workers)
        v['tree_time']+=len(trees)
        v['deaths']+=len(pre[i][2])+(v['hire']-before[i]['hire'])//30-len(workers)
    return now


def summary(pl,v):
    cash,bases,workers,trees=pl
    collectors=[(q,c) for q,c,k in workers.values() if k=='COLLECTOR']
    z={k:round(v[k],4) for k in ['bank','hire','tree','plant','seize','lost_tree','expired','dry',
                                 'no_tree','worker_time','tree_time','deaths','no_bank']}
    return dict(**z,cash=cash,workers=len(workers),collectors=len(collectors),planters=len(workers)-len(collectors),
                trees=len(trees),life=sum(50-age for pos,age in trees.values()),
                cargo=round(sum(c for q,c in collectors),3),
                close=round(sum(c for q,c in collectors if min(dist(q,b) for b in bases.values())<=3),3))


def both(s,led,seat):
    pl=s[0].observation.players
    return [summary(pl[i],led[i]) for i in (seat,1-seat)]


def finger(s,led):
    # Include masked views, referee state, ID counters and accumulated ledger.
    packed=json.dumps([s[0].observation,s[1].observation,idgen._id_dict,led],sort_keys=True)
    return hashlib.sha256(packed.encode()).hexdigest()

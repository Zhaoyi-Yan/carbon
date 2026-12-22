"""Read recorded moves, construct transfer edges, and reconcile every turn with the referee."""
import gzip
import json
import sys
from collections import Counter,defaultdict
from pathlib import Path
from forecast import D, BOX, fleet, centers

HERE=Path(__file__).resolve().parent
OUT=HERE/'evidence'
GEN=HERE.parent
sys.path.insert(1,str(GEN/'x7-study'))
from archive import begin,advance,step,read,write,sha,records,public_list,account,SEED
CROSS=GEN/'x7-cross/evidence'
USED={SEED}|{x['seed'] for x in read(CROSS/'plan.json')['cases']}
LOCAL=[GEN/f'gx{k}/evidence/holdout.jsonl.gz' for k in (4,5,6,7)]

def inputs(folder):
    pub={a['source']['file']:a['source']['hash'] for a in records(GEN/'x7-study/evidence/landmarks.jsonl.gz')
         if a['split']=='public'}
    for path,g in public_list(folder):
        assert sha(path)==pub[g['file']]
        yield dict(split='public',source=g['file'],path=str(path),sha=pub[g['file']],
                   players=[g['strategies'][k]['name'] for k in g['order']],
                   versions=[g['strategies'][k]['id'] for k in g['order']])
    for path in LOCAL:
        for j,g in enumerate(records(path)):
            if g['status']=='completed' and g['seed'] not in USED:
                yield dict(split='local',source=str(path.relative_to(GEN)),index=j,
                           players=[k['name'] for k in g['players']],versions=[k['sha256'] for k in g['players']],
                           seed=g['seed'],game=g)

def build(item):
    public=item['split']=='public'
    if public:
        doc=json.loads(gzip.decompress(Path(item['path']).read_bytes()))
        cfg=doc['configuration']
        item['seed']=cfg['randomSeed']
        assert doc['statuses']==['DONE','DONE']
        seq=doc['steps']
        players=[x[0]['observation']['players'] for x in seq]
        orders=[[p['action'] or {} for p in pair] for pair in seq[1:]]
    else:
        s,e,_=begin(item['seed'])
        cfg=e.configuration
        players=[s[0].observation.players]
        orders=[x[0] for x in item['game']['actions_and_post_cash']]
    assert cfg['moveCost']==cfg['smeltCost']==0 and cfg['treeLifespan']==50
    assert cfg['collectorAbsorptionRate']==.1 and cfg['workerLimit']==10
    assert cfg['recCollectorCost']==cfg['recPlanterCost']==30
    assert cfg['recCollectorIncreaseCost']==cfg['recPlanterIncreaseCost']==0
    bases=centers(players[0])
    assert len(set(bases))==4
    flows=[]
    totals=[Counter(),Counter()]
    # Four per-base bank balances followed by two cash and two hiring balances.
    running=[[0.]*4+[80.,80.,0.,0.]]
    for t,a in enumerate(orders):
        if public:
            account(players[t],players[t+1],a,totals)
        else:
            players.append(advance(s,e,totals,a,item['game']['actions_and_post_cash'][t][1]))
        p,z=players[t:t+2]
        assert centers(z)==bases
        inc=running[-1][:4]
        edges=transition(p,z,a,bases,inc)
        for i in (0,1):
            assert abs(sum(inc[2*i:2*i+2])-totals[i]['bank'])<1.e-5
        running.append(inc+[z[i][0] for i in (0,1)]+[totals[i]['hire'] for i in (0,1)])
        flows.append(edges)
    return players,orders,flows,running

def transition(p,z,a,bases,inc):
    """One outgoing edge per positive old load. Reharvest is not part of that load."""
    cells=defaultdict(list)
    oldtrees={q:i for i in (0,1) for q,age in p[i][3].values() if age<50}
    standing=[{q for q,age in team[3].values() if age>1} for team in z]
    for i in (0,1):
        for u,(q,c) in fleet(p[i]).items():
            cells[step(q,a[i].get(u))].append((c,i,u))
    edges={}
    for q,units in cells.items():
        if not any(c>0 for c,_,_ in units):
            continue
        units.sort()
        if q in bases:
            # Payment to home owner precedes any tree drain, even for a losing arrival.
            slot=bases.index(q)
            inc[slot]+=sum(c for c,_,_ in units)
            edge=('bank',slot,None,1.)
        elif len(units)>1 and units[0][0]==units[1][0]:
            edge=('tree',oldtrees[q],None,1.) if q in oldtrees else ('ground',None,None,1.)
            assert all(u not in z[i][2] for c,i,u in units)
        else:
            _,i,u=units[0]
            worker=z[i][2][u]
            assert worker[0]==q and all(w not in z[k][2] for c,k,w in units[1:])
            # Post-move trees include seizures. New trees (age 1) do not drain this step.
            rate=1-.1*sum(n in standing[1-i] for n in BOX[q])
            carried=sum(c for c,_,_ in units)*rate
            assert worker[1]+1.e-6>=carried,(worker,carried,units)
            if u in a[i]:
                assert abs(worker[1]-carried)<1.e-6
            edge=('carry',i,u,rate)
        for c,i,u in units:
            if c>0:
                edges[u]=edge
    return edges

def trace(flows,t,u,side,amount,horizons):
    """Trace a marked amount, including later transfers. Stop at bank, tree or ground."""
    owner=side
    lost=False
    a=dict(bank=[0.]*4,tree=[0.,0.],ground=0.)
    result={}
    for j in range(1,max(horizons)+1):
        if amount>0:
            kind,k,w,rate=flows[t+j-1][u]
            if kind=='carry':
                lost|=owner!=k
                a['tree'][1-k]+=amount*(1-rate)
                amount*=rate
                u=w
                owner=k
            else:
                if kind=='ground':
                    a['ground']+=amount
                else:
                    a[kind][k]+=amount
                amount=0.
        if j in horizons:
            result[j]=dict(bank=a['bank'][:],tree=a['tree'][:],ground=a['ground'],carried=amount,lost=lost)
    return result

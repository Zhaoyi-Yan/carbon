"""Independently replay both crews' accounts, without loading any policies or re-searching."""
from batch import get_plan,origin,edit
from design import *
from statistics import mean,median
import json
import gzip
import csv
import io

H=(10,20,30)
COUNTS='bank hire tree dry plant seize lost_tree deaths tree_time worker_time'.split()
EFFECT='net bank hire tree dry deaths pressure6 target6 cargo workers life trees'.split()
PAIRS=[('reserve','reserve','original'),('restore','restore','original'),
       ('press','press','original'),('convoy','lead','original'),
       ('convoy','pair','original'),('convoy','pair','lead')]

def replay(c,row):
    i,t=c['seat'],c['t']
    archive=origin(c)
    s,e,v=begin(c['seed'])
    assert mapkey(s[0].observation)==c['layout']
    for a,cash in archive[:-1]:
        advance(s,e,v,a,cash)
    assert finger(s,v)==row['start']
    ps=s[0].observation.players
    opt={k:c[k] for k in ['units','test','base']}
    assert opt in list(available(t,ps[i],ps[1-i],archive[-1][0][i]))
    start=both(s,v,i)
    home={b:k for k in (0,1) for b in ps[k][1].values()}
    events=[[],[]]
    covered=[[],[]]
    dry=[[],[]]
    bank=[0.,0.]
    modified=[]
    finished=set()
    totals={}
    units={u:ps[i][2][u] for u in c['units']}
    traces=[]
    for j,(orders,post,proposed) in enumerate(row['steps']):
        assert not all(p.status=='DONE' for p in s)
        ps=s[0].observation.players
        plans=orders.copy()
        if proposed is not None:
            plans[i]=proposed
            assert plans[i]!=orders[i]
            modified.append(j)
        if not j:
            assert plans==archive[-1][0]
            if row['arm']=='original':
                assert post==archive[-1][1]
        assert edit(c,row['arm'],j,ps,plans,finished)==orders[i]
        for k in (i,1-i):
            for worker,q,amount in carriers(ps[k]):
                x=step(q,orders[k].get(worker))
                if x in home and amount>0:
                    side=home[x]
                    events[side].append([j+1,worker,x,round(amount,4)])
                    bank[side]+=amount
        now=advance(s,e,v,orders,post)
        if j<6 and units:
            changes={}
            for u in units:
                if u in ps[i][2]:
                    q,cargo,_=ps[i][2][u]
                    dest=step(q,orders[i].get(u))
                    opp=[(w,round(co,3)) for w,(y,co,k) in ps[1-i][2].items()
                         if step(y,orders[1-i].get(w))==dest]
                    changes[u]=dict(q=q,dest=dest,load=round(cargo,3),proposed=plans[i].get(u),
                                    arrived=now[i][2].get(u),contact=opp)
                    if orders[i].get(u)!=plans[i].get(u):
                        assert not any(w!=u and step(y,orders[i].get(w))==dest
                                       for w,(y,_,_) in ps[i][2].items())
                        assert not any(k in orders[i] and b==dest for k,b in ps[i][1].items())
            traces.append(changes)
        if j<6:
            for k in (i,1-i):
                covered[k].append([b for b in now[k][1].values() if near(now[1-k],b)])
        for k in (i,1-i):
            dry[k].append(int(now[k][0]<20 and not now[k][3]))
        if j+1 in H or j+1==len(row['steps']):
            end=both(s,v,i)
            balances=[]
            for r,k in enumerate((i,1-i)):
                a,b=start[r],end[r]
                values={key:round(b[key]-a[key],4) for key in COUNTS}
                net=round(b['cash']-a['cash'],2)
                assert abs(bank[k]-values['bank'])<.00011 and sum(dry[k])==values['dry']
                assert abs(net-(values['bank']-values['hire']+values['tree']))<.00021
                assert a['workers']+values['hire']//30-values['deaths']==b['workers']
                balances.append(dict(**values,net=net,cash=b['cash'],workers=b['workers'],trees=b['trees'],
                     life=b['life'],cargo=b['cargo'],pressure6=sum(map(len,covered[k])),
                     target6=sum(c['base'] in cells for cells in covered[k])))
            margin=round(balances[0]['cash']-balances[1]['cash'],2)
            totals[str(j+1)]=dict(ours=balances[0],foe=balances[1],gap=margin,
                                  change=round(balances[0]['net']-balances[1]['net'],2))
    n=len(row['steps'])
    assert n==30 or all(p.status=='DONE' for p in s)
    assert (row['arm']=='original')== (len(modified)==0)
    assert (row['arm']=='original') or modified[0]==0
    return dict(id=c['id'],arm=row['arm'],start=start,initial_units=units,totals=totals,
                modified=modified,moves=traces,deliveries=[events[i],events[1-i]],
                dry_turns=[[j+1 for j,x in enumerate(dry[k]) if x] for k in (i,1-i)])

def analyze(cases,rows):
    table=[]
    aggregates=[]
    keyed={(r['id'],r['arm']):r for r in rows}
    for test,treat,control in PAIRS:
        for h in H:
            subset=[]
            for c in cases:
                if c['test']!=test:
                    continue
                cid=c['id']
                z,b=(keyed[cid,a]['totals'][str(h)] for a in [treat,control])
                out={k:c[k] for k in ['id','test','seed','seat','actor','foe','t']}
                out.update(h=h,treat=treat,control=control,
                    start_gap=round(z['gap']-z['change'],2),
                    base_gap=b['gap'],new_gap=z['gap'],delta_gap=round(z['gap']-b['gap'],2))
                for who in ['ours','foe']:
                    for k in ('net','bank','tree','hire','dry','cargo','workers','trees','life'):
                        out[f'base_{who}_{k}']=b[who][k]
                        out[f'new_{who}_{k}']=z[who][k]
                    for k in EFFECT:
                        out[f'd_{who}_{k}']=round(z[who][k]-b[who][k],4)
                assert abs(out['delta_gap']-out['d_ours_net']+out['d_foe_net'])<.0001
                subset.append(out)
            def stats(k):
                v=[r[k] for r in subset]
                return dict(mean=round(mean(v),4),median=round(median(v),4),
                            up=sum(x>0 for x in v),down=sum(x<0 for x in v),
                            values=v)
            agg=dict(test=test,treat=treat,control=control,h=h,ids=[r['id'] for r in subset],
                     stats={k:stats(k) for k in subset[0] if k.startswith('d_') or k in (
                         'base_gap','new_gap','delta_gap','base_ours_net','base_foe_net','new_ours_net','new_foe_net')})
            table.extend(subset)
            aggregates.append(agg)
    return table,aggregates

def emit(path,content):
    if path.exists() or '--verify' in sys.argv:
        assert path.read_bytes()==content,path
    else:
        path.write_bytes(content)

def compact(obj):
    return json.dumps(obj,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode()

if __name__=='__main__':
    plan=get_plan()
    pool=OUT/'openings.jsonl.gz'
    if not pool.exists() and '--verify' not in sys.argv:
        emit(pool,gzip.compress(b''.join(compact(x)+b'\n' for x in read(Path(sys.argv[1]))),mtime=0))
    assert plan==select(list(records(pool)))
    cases=plan['cases']
    raw=list(records(OUT/'branches.jsonl.gz'))
    assert [(r['id'],r['arm']) for r in raw]==[(c['id'],a) for c in cases for a in ARMS[c['test']]]
    rows=[replay(cases[r['id']-1],r) for r in raw]
    table,agg=analyze(cases,rows)
    assert len(table)==(18+10)*3 and len(raw)==41
    emit(OUT/'ledgers.jsonl',b''.join(compact(r)+b'\n' for r in rows))
    emit(OUT/'summary.jsonl',b''.join(compact(r)+b'\n' for r in agg))
    out=io.StringIO()
    wt=csv.DictWriter(out,list(table[0]),lineterminator='\n')
    wt.writeheader()
    wt.writerows(table)
    emit(OUT/'paired.csv',out.getvalue().encode())
    print('Verified',len(cases),'boards,',len(rows),'lines,',sum(len(r['steps']) for r in raw),'turns,',len(table),'paired comparisons')

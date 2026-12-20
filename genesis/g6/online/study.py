"""Analysis of public Carbon replay transitions. Seat indices follow the index order."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from statistics import mean,median
import hashlib,json,gzip,sys

ME='0c99c52dfd4059bccd6c9a90c22e3652'
PRE='212398c8e2304a47b829f331598f5dcb'
DOU='3e636d9fdbd75cfa205b2780bb0544ea'
NEW='6720afc7b0d271f4838939daae67bbbe'
TOP='34a8d3d96f7ae0de5476ea7cd5c10ecd'
DIRECT='b0e32145e1bdb7c66208c04425b260ba'
VECTORS={None:(0,0),'UP':(-1,0),'RIGHT':(0,1),'DOWN':(1,0),'LEFT':(0,-1)}
CELLS=range(225)
def move(p,a):
    y,x=VECTORS[a]
    return (p//15+y)%15*15+(p%15+x)%15
def dist(p,q):
    i,j=abs(p//15-q//15),abs(p%15-q%15)
    return min(i,15-i)+min(j,15-j)
D=[[dist(i,j) for j in CELLS] for i in CELLS]
N=[[(p//15+a)%15*15+(p%15+b)%15 for a in (-1,0,1) for b in (-1,0,1)] for p in CELLS]
def read(f):
    return json.loads(f.read_bytes())
def save(f,obj):
    f.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def point(p):
    col=[(q,b) for q,b,k in p[2].values() if k=='COLLECTOR']
    d=[min(D[q][j] for j in p[1].values()) for q,b in col]
    cargo=sum(b for q,b in col)
    return dict(cash=p[0],cargo=round(cargo,3),stock=round(p[0]+cargo,3),
                near5=round(sum(b for (_,b),k in zip(col,d) if k<=5),3),
                trees=len(p[3]),collectors=len(col),planters=len(p[2])-len(col))

def account(frames,cfg):
    assert cfg['moveCost']==cfg['smeltCost']==cfg['recCollectorIncreaseCost']==cfg['recPlanterIncreaseCost']==0
    assert cfg['recPlanterCost']==cfg['recCollectorCost']==30 and cfg['size']==15
    series=[[point(p)] for p in frames[0][0]['observation']['players']]
    events=[[],[]]
    shared=[[],[]]
    for t in range(1,300):
        prev=frames[t-1][0]['observation']['players']
        ob=frames[t][0]['observation']
        pl=ob['players']
        homes={q:s for s,p in enumerate(prev) for q in p[1].values()}
        rec=[Counter(),Counter()]
        active=sum(age<cfg['treeLifespan'] for p in prev for q,age in p[3].values())
        market=cfg['plantCost']+cfg['plantCostInflationRatio']*(cfg['plantCostInflationBase']**active)
        for s in (0,1):
            cash,bases,ws,forest=prev[s]
            act=frames[t][s]['action'] or {}
            r=rec[s]
            r['delta']=pl[s][0]-cash
            r['tree_time']=len(forest)
            r['gross']=sum(ob['trees'][k][1] or 0 for k in pl[s][3])
            added=pl[s][3].keys()-forest.keys()
            r['seize']=len(added & prev[1-s][3].keys())
            r['plant']=len(added)-r['seize']
            r['plant_spend']=r['plant']*(cfg['plantCost'] if len(forest)<=cfg['playerTreeProtectiveNumber'] else market)
            r['seize_spend']=r['seize']*cfg['seizeCost']
            r['net']=r['gross']-r['plant_spend']-r['seize_spend']
            for uid in bases:
                if uid in act and cash>=30 and len(ws)+r['hires']<cfg['workerLimit']:
                    r['hires']+=1
                    r['hiring']+=30
                    cash-=30
            charged=Counter()
            for uid,(q,age) in pl[1-s][3].items():
                if uid in prev[s][3] or uid in prev[1-s][3]:
                    charged.update(N[q])
            for uid,(q,b,k) in pl[s][2].items():
                if k=='COLLECTOR' and b and charged[q]:
                    rate=charged[q]*cfg['collectorAbsorptionRate']
                    rec[1-s]['siphon']+=b*rate/(1-rate)
            delivered=defaultdict(list)
            for uid,(p,b,k) in ws.items():
                a=act.get(uid)
                q=move(p,a)
                if k=='PLANTER':
                    r['dead_p']+=int(uid not in pl[s][2])
                    r['p_steps']+=1
                    continue
                r['c_steps']+=1
                event=dict(t=t,worker=uid,load=round(b,3),dest=q)
                if b>0 and q in homes:
                    owner=homes[q]
                    rec[owner]['bank']+=b
                    rec[owner]['trips']+=1
                    events[owner].append(dict(**event,kind='bank'))
                    if owner==s:
                        delivered[q].append(dict(id=uid,load=round(b,4),dead=uid not in pl[s][2]))
                if uid not in pl[s][2]:
                    r['dead_c']+=1
                    r['lost']+=b
                    if b>0 and any(v==q and job=='COLLECTOR' for v,_,job in pl[1-s][2].values()):
                        rec[1-s]['captured']+=b
                    if b>=70:
                        r['dead_heavy']+=1
                        events[s].append(dict(**event,kind='lost'))
                if b>=70:
                    r['heavy']+=1
                    r['hold']+=int(not a)
                    r['back']+=int(min(D[q][z] for z in bases.values())<min(D[p][z] for z in bases.values()))
            for dest,team in delivered.items():
                if len(team)>=2:
                    shared[s].append(dict(step=t,home=dest,arrivals=team))
        for s,r in enumerate(rec):
            r['other']=r['delta']-r['bank']-r['net']+r['hiring']
            r['ground']=r['gross']-r['siphon']
            r['tree_paid']=rec[1-s]['siphon']
            assert r['ground']>=-.02,(r,t)
            series[s].append(dict(**point(pl[s]),**r))
    return series,events,shared

FIELDS='delta bank trips gross siphon ground tree_paid plant seize plant_spend seize_spend net hires hiring other lost captured dead_c dead_p dead_heavy p_steps c_steps heavy hold back tree_time'.split()
PERIODS=[(0,100),(100,190),(190,225),(225,250),(250,260),(260,275),(275,299),
         (225,299),(250,299),(0,299),(190,299),(200,250),(200,299),(260,299)]
def period(series,start,end):
    r=Counter()
    for step in series[start+1:end+1]:
        for k in FIELDS:
            r[k]+=step.get(k,0)
    out={k:round(v,3) for k,v in r.items()}
    out['load']=round(r['bank']/max(1,r['trips']),2)
    out['back_rate']=round(r['back']/max(1,r['heavy']),5)
    out['hold_rate']=round(r['hold']/max(1,r['heavy']),5)
    out['trees']=round(r['tree_time']/(end-start),3)
    out['collectors']=round(r['c_steps']/(end-start),3)
    out['planters']=round(r['p_steps']/(end-start),3)
    out['cash']=series[end]['cash']
    out['cargo']=series[end]['cargo']
    out['stock']=series[end]['stock']
    return out


def run(args):
    f,g,ids,idx=args
    obj=json.loads(gzip.decompress(f.read_bytes()))
    frames=obj['steps']
    assert len(frames)==300
    for s in (0,1):
        assert abs(g['scores'][g['order'][s]]-frames[-1][0]['observation']['players'][s][0])<.02
    seq,events,shared=account(frames,obj['configuration'])
    result=dict(shared=shared,match=g['id'],game=g['game'],file=g['file'],sha256=digest(f),snapshot=idx,
                seed=obj['configuration'].get('randomSeed'),finished=g['finished'],ids=ids,
                names=[g['strategies'][k]['name'] for k in g['order']],
                periods={f'{a}-{b}':[period(v,a,b) for v in seq] for a,b in PERIODS})
    if ME in ids:
        result.update(events=events,series=seq)
    return result


def batch(board,folders):
    players=board['strategies']+board['extra']
    ranks={r['id']:r['board_rank'] for r in players if r['board']=='heavy'}
    jobs=[]
    seen=set()
    for tag,p in enumerate(folders):
        for g in read(p/'index.json'):
            key=(g['id'],g['game'])
            if key in seen:
                continue
            seen.add(key)
            ids=[g['strategies'][k]['id'] for k in g['order']]
            if not set(ids).intersection({ME,PRE,DOU,TOP,NEW}):
                continue
            if g['steps']!=299 or set(g['statuses'].values())!={'DONE'}:
                continue
            jobs.append((p/g['file'],g,ids,tag))
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map(run,jobs))
    return rows,ranks


if __name__=='__main__':
    out,*folders=map(Path,sys.argv[1:])
    board=read(out/'board.json')
    rows,ranks=batch(board,folders)
    save(out/'ranks.json',ranks)
    data='\n'.join(json.dumps(r,ensure_ascii=False,separators=(',',':')) for r in rows)+'\n'
    (out/'study.jsonl.gz').write_bytes(gzip.compress(data.encode(),mtime=0))
    for p in (ME,PRE,DOU,NEW,TOP):
        sub=[r for r in rows if p in r['ids']]
        print(p[:6],len(sub),sum(r['periods']['0-299'][r['ids'].index(p)]['cash']>r['periods']['0-299'][1-r['ids'].index(p)]['cash'] for r in sub))
    print('total',len(rows))

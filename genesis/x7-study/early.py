"""Two earlier decision points chosen after the t=55 diagnostic. No map sweep."""
from core import *
import forks as f
from concurrent.futures import ProcessPoolExecutor

CONFIG={0:(35,('recorded','cancel','collector')),1:(40,('recorded','plant','move'))}
PLAN=dict(seed=SEED,policy=XHASH,foe=KHASH,length=30,depths=[3,5],
          seat0='35 -> 36: hire a second planter, hold the money, or hire a collector at base 160',
          seat1='40 -> 41: hire at 70 + stay on 119, remove hire + stay, or remove hire + move UP',
          fixed='intervention is one decision. Keep other workers and first opponent reply fixed, then replan.',
          status='Exploratory follow-up on both seats. Same budgets as primary study.')


def edit(arm,t,s,i,acts):
    if t!=CONFIG[i][0]:
        return
    cash,bases,workers,trees=s[0].observation.players[i]
    ours=acts[i]
    key=next(k for k in bases if k in ours)
    if i==0:
        assert ours[key]=='RECPLANTER' and bases[key]==160
        if arm=='collector':
            ours[key]='RECCOLLECTOR'
        if arm=='cancel':
            del ours[key]
    else:
        assert ours[key]=='RECCOLLECTOR' and bases[key]==70
        planter=next(u for u,(q,c,k) in workers.items() if k=='PLANTER' and q==119)
        assert planter not in ours
        if arm in ('plant','move'):
            del ours[key]
        if arm=='move':
            ours[planter]='UP'


def set_case(i):
    f.T,f.ARMS=CONFIG[i]
    f.modify=edit


def run(job):
    set_case(job[0])
    return f.run(job)


def audit(folder):
    games=lookup()
    assert read(folder/'early-plan.json')==PLAN
    data=list(records(folder/'early.jsonl.gz'))
    assert [(r['seat'],r['depth'],r['arm']) for r in data]==[(i,d,k) for i in (0,1) for d in f.DEPTHS for k in CONFIG[i][1]]
    rows=[]
    for r in data:
        set_case(r['seat'])
        out=f.parse(r,games[r['seat']])
        rows.append(out)
        ref=next(a for a in rows if (a['seat'],a['depth'],a['arm'])==(r['seat'],r['depth'],'recorded'))
        for t,p in out['points'].items():
            p['relative']=round(p['margin']-ref['points'][t]['margin'],2)
        assert out['points']['1']['teams'][0]['plant']==int(r['arm']=='plant')
    return rows


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--verify' not in sys.argv:
        paths=list(map(Path,sys.argv[2:]))
        write(folder/'early-plan.json',PLAN)
        assert not (folder/'early.jsonl.gz').exists()
        with ProcessPoolExecutor(4) as pool:
            results=list(pool.map(run,[(i,d,paths) for i in (0,1) for d in f.DEPTHS]))
        with gzip.GzipFile(str(folder/'early.jsonl.gz'),'wb',mtime=0) as stream:
            for branch in results:
                for r in branch:
                    stream.write(json.dumps(r,separators=(',',':')).encode()+b'\n')
    rows=audit(folder)
    if '--verify' in sys.argv:
        assert read(folder/'early.json')==rows
    else:
        write(folder/'early.json',rows)
    for r in rows:
        p=r['points']
        print(r['seat'],r['depth'],r['arm'],[p[str(j)]['relative'] for j in (10,20,30)],p['30']['margin'])

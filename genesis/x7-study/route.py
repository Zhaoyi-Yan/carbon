"""Exploratory two-cell delivery probe after the alternate-base recruit."""
from core import *
import forks as f
from concurrent.futures import ProcessPoolExecutor

ARMS=('direct','escort')
PLAN=dict(start=55,seed=SEED,depths=[3,5],horizon=20,policy=XHASH,foe=KHASH,
          anchor='same as other_base, 56 has an empty collector at home and a loaded ally two cells to its right',
          direct='request two straight moves home for that runner',
          escort='first wait while the empty collector steps to the intervening cell. Then send the runner home, '
                 'moving the escort back to base if still present.',
          caution='Geometry chosen from the two historical cases. No use of current enemy orders. '
                  'No lookahead or random-map estimate, no more branches after these.')


def edit(arm,t,s,i,acts):
    if t==55:
        original('other_base',55,s,i,acts)
        return
    if t>58:
        return
    home=[64,70][i]
    p=s[0].observation.players[i]
    mine=p[2]
    a=acts[i]
    runner='player-%d-worker-%d'%(i,[8,7][i])
    if t==56:
        assert mine[runner][0]==home+2 and mine[runner][1]>30
    if runner not in mine:
        return
    q,c,k=mine[runner]
    if arm=='escort' and t==56:
        guard=next(key for key,(pos,c,kind) in mine.items() if pos==home and c==0 and kind=='COLLECTOR')
        a[guard]='RIGHT'
        a.pop(runner,None)
        return
    if arm=='escort' and t==57:
        for key,(pos,load,kind) in mine.items():
            if pos==home+1 and load==0 and kind=='COLLECTOR':
                a[key]='LEFT'
    if q==home+2-(t-56-int(arm=='escort')) and q>home:
        a[runner]='LEFT'


original=f.modify


def configure():
    f.modify=edit
    f.T=55
    f.LENGTH=20
    f.ARMS=ARMS


def run(job):
    configure()
    return f.run(job)


def audit(folder):
    configure()
    games=lookup()
    assert read(folder/'route-plan.json')==PLAN
    data=list(records(folder/'route.jsonl.gz'))
    assert [(r['seat'],r['depth'],r['arm']) for r in data]==[(i,d,k) for i in (0,1) for d in f.DEPTHS for k in ARMS]
    anchors={(a['seat'],a['depth']): a for a in records(folder/'forks.jsonl.gz') if a['arm']=='other_base'}
    cases=read(folder/'forks.json')
    rows=[]
    for r in data:
        i=r['seat']
        a=anchors[(i,r['depth'])]
        assert r['start']==a['start'] and r['steps'][0]==a['steps'][0]
        assert r['steps'][1][0][1-i]==a['steps'][1][0][1-i]
        assert (r['steps'][1][2] or r['steps'][1][0][i])==a['steps'][1][0][i]
        out=f.parse(r,games[i])
        ref=next(k for k in cases if (k['seat'],k['depth'],k['arm'])==(i,r['depth'],'other_base'))
        for t,p in out['points'].items():
            p['relative_to_other_base']=round(p['margin']-ref['points'][t]['margin'],2)
        s,e,v=begin(SEED)
        for t in range(55):
            advance(s,e,v,*games[i]['actions_and_post_cash'][t])
        path=[]
        for j,(o,m,over) in enumerate(r['steps'][:4]):
            p=advance(s,e,v,o,m)
            worker=p[i][2].get('player-%d-worker-%d'%(i,[8,7][i]))
            path.append(dict(step=56+j,worker=worker,bank=round(v[i]['bank']-out['initial'][0]['bank'],3)))
        out['runner']=path
        rows.append(out)
    return rows


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--verify' not in sys.argv:
        paths=list(map(Path,sys.argv[2:]))
        write(folder/'route-plan.json',PLAN)
        assert not (folder/'route.jsonl.gz').exists()
        with ProcessPoolExecutor(4) as pool:
            results=list(pool.map(run,[(i,d,paths) for i in (0,1) for d in f.DEPTHS]))
        with gzip.GzipFile(str(folder/'route.jsonl.gz'),'wb',mtime=0) as stream:
            for branch in results:
                for r in branch:
                    stream.write(json.dumps(r,separators=(',',':')).encode()+b'\n')
    rows=audit(folder)
    if '--verify' in sys.argv:
        assert read(folder/'route.json')==rows
    else:
        write(folder/'route.json',rows)
    for r in rows:
        p=r['points']
        print(r['seat'],r['depth'],r['arm'],[g['bank'] for g in r['runner']],p['20']['teams'][0]['bank'],
              p['20']['teams'][0]['dry'],p['20']['relative_to_other_base'])

"""A small, fixed-depth, paired diagnostic on a single failure map."""
from core import *
from types import SimpleNamespace
import copy
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

OTHER=False
T=55
LENGTH=30
DEPTHS=(3,5)
ARMS=('recorded','cancel','other_base','reserve')
PLAN=dict(seed=SEED,policy=XHASH,foe=KHASH,first_turn=T,horizon=LENGTH,
          depths=list(DEPTHS),arms=list(ARMS),recorded='both archived actions for 55 -> 56 only',
          cancel='remove only X7 recruit on 55 -> 56',
          other_base='move only that recruit to the other base',
          reserve='cancel and veto subsequent hires leaving less than 20 through 62 -> 63',
          outcomes='cash margin shift vs recorded at 10/20/30, deposits, tree income, workers, dry turns',
          budget='equal depth, normal pruning, wall clock disabled, replan from 56; no saved future actions',
          history='masked, pre-fork opponent beliefs rebuilt with full batch sizes')


def agent(name,path,depth):
    assert sha(path)==(XHASH if name=='X7' else KHASH)
    src=path.read_text()
    a='        ow_l,ob_l=self._predict(state,pid,known,ow_l,ob_l)'
    b='cap=min(rem_moves,14 if rem_moves<=18 else 10)'
    assert src.count(a)==src.count(b)==1
    src=src.replace(a,a+'\n        if _warming: return {}').replace(b,'cap='+str(depth))
    m=benchmark.load_strategy('diag_'+name,path,source=src.encode())
    m.time=SimpleNamespace(perf_counter=lambda:0.)
    m._warming=True
    return m


def modify(arm,t,s,i,acts):
    if t>T and not (arm=='reserve' and t<T+8):
        return
    ours=acts[i]
    cash,bases,workers,trees=s[0].observation.players[i]
    if t==T:
        hired=[k for k in bases if k in ours]
        assert len(hired)==1 and ours[hired[0]]=='RECCOLLECTOR'
        if arm in ('cancel','reserve'):
            del ours[hired[0]]
        if arm=='other_base':
            new=next(k for k in bases if k!=hired[0])
            assert not any(step(q,ours.get(key))==bases[new] for key,(q,c,w) in workers.items())
            ours[new]=ours.pop(hired[0])
    elif arm=='reserve':
        for key in bases:
            if key not in ours:
                continue
            if cash<50:
                del ours[key]
            else:
                cash-=30


def run(job):
    seat,depth,files=job
    game=lookup()[seat]
    s,e,v=begin(SEED)
    mods=[agent('X7',files[0],depth),agent('K',files[1],depth)][::1-2*seat]
    archive=game['actions_and_post_cash']
    for t in range(T+1):
        for i,m in enumerate(mods):
            m.agent(benchmark.observe(s,i,t),e.configuration)
        if t<T:
            advance(s,e,v,*archive[t])
    initial=finger(s,v)
    ids=idgen._id_dict.copy()
    history=[m._AGENT for m in mods]
    refs={id(net):net for m in mods for net in (m._NET_MAIN,m._NET_ROLL)}
    results=[]
    for arm in ARMS:
        ss,ee,log=copy.deepcopy((s,e,v))
        idgen._id_dict.clear()
        idgen._id_dict.update(ids)
        assert initial==finger(ss,log)
        for m,bot in zip(mods,history):
            m._warming=False
            m._AGENT=copy.deepcopy(bot,refs.copy())
        steps=[]
        for t in range(T,T+LENGTH):
            if t==T:
                acts=copy.deepcopy(archive[t][0])
            else:
                acts=[m.agent(benchmark.observe(ss,i,t),ee.configuration) for i,m in enumerate(mods)]
                for m in mods:
                    a=m._AGENT.last_stats
                    assert a['d_reached']==depth or a['n_cands']==1, a
            proposal=copy.deepcopy(acts)
            modify(arm,t,ss,seat,acts)
            advance(ss,ee,log,acts,archive[t][1] if t==T and arm=='recorded' else None)
            steps.append([acts,[p[0] for p in ss[0].observation.players],
                          proposal[seat ^ int(OTHER)] if proposal!=acts else None])
            if all(p.status=='DONE' for p in ss):
                break
        results.append(dict(seat=seat,depth=depth,arm=arm,start=initial,steps=steps))
    return results


def parse(row,g):
    s,e,v=begin(SEED)
    for k in range(T):
        advance(s,e,v,*g['actions_and_post_cash'][k])
    assert row['start']==finger(s,v)
    i=row['seat']
    orig=both(s,v,i)
    points={}
    for j,(acts,cash,over) in enumerate(row['steps'],1):
        a=copy.deepcopy(acts)
        if j==1:
            a=copy.deepcopy(g['actions_and_post_cash'][T][0])
        if over is not None:
            a[i ^ int(OTHER)]=over
        modify(row['arm'],T+j-1,s,i,a)
        assert a==acts
        advance(s,e,v,acts,cash)
        if j in (1,8,10,20,30,len(row['steps'])):
            states=both(s,v,i)
            changes=[]
            for b,c in zip(orig,states):
                part={k:round(c[k]-b[k],4) for k in ('bank','hire','tree','plant','seize','expired','deaths','dry','tree_time','worker_time')}
                changes.append({**part,**{k:c[k] for k in ('cash','cargo','trees','workers','planters','collectors')}})
            points[str(j)]=dict(teams=changes,margin=round(states[0]['cash']-states[1]['cash'],2))
    return dict(seat=i,depth=row['depth'],arm=row['arm'],initial=orig,points=points,
                overridden=[T+j for j,line in enumerate(row['steps']) if line[2] is not None])


def audit(folder):
    data=list(records(folder/'forks.jsonl.gz'))
    assert [(a['seat'],a['depth'],a['arm']) for a in data]==[(i,d,k) for i in (0,1) for d in DEPTHS for k in ARMS]
    src=lookup()
    assert read(folder/'protocol.json')==PLAN
    rows=[parse(r,src[r['seat']]) for r in data]
    for r in rows:
        base=next(g for g in rows if (g['seat'],g['depth'],g['arm'])==(r['seat'],r['depth'],'recorded'))
        for t,p in r['points'].items():
            p['relative']=round(p['margin']-base['points'][t]['margin'],2)
    return rows


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--verify' not in sys.argv:
        files=list(map(Path,sys.argv[2:]))
        assert len(files)==2
        folder.mkdir(exist_ok=True)
        assert not (folder/'forks.jsonl.gz').exists()
        write(folder/'protocol.json',PLAN)
        with ProcessPoolExecutor(4) as pool:
            groups=list(pool.map(run,[(i,d,files) for i in (0,1) for d in DEPTHS]))
        with gzip.GzipFile(str(folder/'forks.jsonl.gz'),'wb',mtime=0) as stream:
            for group in groups:
                for r in group:
                    stream.write(json.dumps(r,separators=(',',':')).encode()+b'\n')
    rows=audit(folder)
    if '--verify' in sys.argv:
        assert read(folder/'forks.json')==rows
    else:
        write(folder/'forks.json',rows)
    for r in rows:
        p=r['points']
        print(r['seat'],r['depth'],r['arm'],r['overridden'],[p[str(j)]['relative'] for j in (10,20,30)],p['30']['margin'])

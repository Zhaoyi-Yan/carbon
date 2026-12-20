"""Overlap-aware case study. Every remaining action uses search, on both sides."""
from concurrent.futures import ProcessPoolExecutor
from common9 import *
from check9 import W,SOURCE
from forks9 import advance
import gzip


def init(baseline,path,folder):
    global frames,strategies,seed
    ref=next(z for z in json.loads((PRIOR.parent/'online/evidence/sources.json').read_bytes())
             if z['file'].endswith(SOURCE))
    assert digest(path)==ref['sha256']
    seed=ref['seed']
    frames=json.loads(gzip.decompress(path.read_bytes()))['steps']
    candidate=folder/name('combined')
    assert digest(candidate)==json.loads((folder/'schedule.json').read_bytes())['candidate']['sha256']
    strategies=[load_agent(baseline),benchmark.load_strategy('replan_g9',candidate,source=candidate.read_bytes())]
    for v in strategies:
        v._CLOCK=lambda:0.


def run(task):
    start,mode=task
    st,env=benchmark.new_game(seed,300)
    st[0].observation.full_carbon=frames[0][0]['observation']['full_carbon']
    bases=[q for side in st[0].observation.players for q in side[1].values()]
    for s,v in enumerate(strategies):
        v._TRACKER=v.BeliefTracker(s,bases)
        v._HIST=v.HistoryTracker()
        v._G4_PREV=None
        v._G4_SKILL.fill(0.)
        for k in v._G4_TRACE:
            v._G4_TRACE[k]=0
    v._G9_C,v._G9_T,v._G9_M,v._G9_E=flags(mode)
    for t in range(start):
        for s,v in enumerate(strategies):
            v._TRACKER.update(benchmark.observe(st,s,t))
            v._HIST.update(st[0].observation.players,s)
        advance(st,env,[z['action'] or {} for z in frames[t+1]])
    assert st[0].observation.players==frames[start][0]['observation']['players']
    result=dict(start=start,mode=mode,seed=seed,seat=1,opponent=G6,steps=[],checkpoints={})
    bank=[0.,0.]
    event=None
    for t in range(start,299):
        before=st[0].observation.players
        orders=[a.agent(benchmark.observe(st,s,t),env.configuration) for s,a in enumerate(strategies)]
        if t==start:
            result['first']=orders[1].get(W,'WAIT')
        for s in (0,1):
            for u,(p,b,k) in before[s][2].items():
                q=v.move_pos(p,v.ACT_TO_IDX[orders[s].get(u)])
                if q in before[s][1].values():
                    bank[s]+=b
                    if u==W and not event:
                        event=['home',t+1,round(b,2)]
        cash=advance(st,env,orders)
        if not event and W not in st[0].observation.players[1][2]:
            event=['dead',t+1,round(before[1][2][W][1],2)]
        result['steps'].append([orders,cash])
        if t-start+1 in (10,20) or t==298:
            result['checkpoints'][str(t+1)]=dict(margin=round(cash[1]-cash[0],2),bank=round(bank[1]-bank[0],2))
    result['event']=event
    return result


def verify(rows,path):
    frames=json.loads(gzip.decompress(path.read_bytes()))['steps']
    assert [(r['start'],r['mode']) for r in rows]==[(t,m) for t in (254,257,262) for m in MODES]
    for r in rows:
        st,env=benchmark.new_game(r['seed'],300)
        st[0].observation.full_carbon=frames[0][0]['observation']['full_carbon']
        for t in range(r['start']):
            advance(st,env,[z['action'] or {} for z in frames[t+1]])
        assert len(r['steps'])==299-r['start']
        assert st[0].observation.players==frames[r['start']][0]['observation']['players']
        for t,(orders,cash) in enumerate(r['steps'],r['start']+1):
            assert advance(st,env,orders)==cash
            if str(t) in r['checkpoints']:
                assert round(cash[1]-cash[0],2)==r['checkpoints'][str(t)]['margin']
        if r['mode']=='G6':
            anchor=r['steps'][0][0][0]
        assert r['steps'][0][0][0]==anchor


if __name__=='__main__':
    folder,src=map(Path,sys.argv[1:3])
    target=folder/'redecision.jsonl.gz'
    if '--verify' in sys.argv:
        rows=[json.loads(line) for line in gzip.open(target)]
    else:
        jobs=[(t,m) for t in (254,257,262) for m in MODES]
        with ProcessPoolExecutor(6,initializer=init,initargs=(Path(sys.argv[3]),src,folder)) as pool:
            rows=list(pool.map(run,jobs))
        raw=''.join(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n' for r in rows)
        target.write_bytes(gzip.compress(raw.encode(),mtime=0))
    verify(rows,src)
    print('Checked',len(rows),'overlapping endgames on one archived map.')

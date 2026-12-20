"""One observed joint opening, then two independent frozen G6 agents for 20 steps."""
from concurrent.futures import ProcessPoolExecutor
from return_path import *

def init(baseline,src):
    global agents,frames,seed
    assert digest(baseline)==G6
    agents=[benchmark.load_strategy(f'g6_replan_{s}',baseline,source=baseline.read_bytes()) for s in (0,1)]
    for v in agents:
        v._CLOCK=lambda:0.
    obj=json.loads(gzip.decompress(src.read_bytes()))
    frames=obj['steps']
    seed=obj['configuration']['randomSeed']


def task(key):
    start,mode=key
    st,env=benchmark.new_game(seed,300)
    st[0].observation.full_carbon=frames[0][0]['observation']['full_carbon']
    bases=[q for p in st[0].observation.players for q in p[1].values()]
    for s,v in enumerate(agents):
        v._TRACKER=v.BeliefTracker(s,bases)
        v._HIST=v.HistoryTracker()
        v._G4_PREV=None
        v._G4_SKILL.fill(0.)
        for k in v._G4_TRACE:
            v._G4_TRACE[k]=0
    for t in range(start+1):
        for s,v in enumerate(agents):
            v._TRACKER.update(benchmark.observe(st,s,t))
            v._HIST.update(st[0].observation.players,s)
        if t<start:
            play(st,env,[r['action'] or {} for r in frames[t+1]])
    assert st[0].observation.players==frames[start][0]['observation']['players']
    moves=[]
    event=None
    changed=[]
    points={}
    for i in range(20):
        t=start+i
        if not i:
            cmd=[dict(r['action'] or {}) for r in frames[t+1]]
        else:
            cmd=[v.agent(benchmark.observe(st,s,t),env.configuration) for s,v in enumerate(agents)]
        before=st[0].observation.players
        if event is None:
            p,b,_=before[1][2][W]
            if mode=='return' or (mode=='one' and not i):
                alt=route(before,cmd[1],W)
                if alt:
                    next_action=alt[0][0]
                    if next_action!=cmd[1].get(W):
                        changed.append(t)
                    cmd[1][W]=next_action
                elif not i:
                    raise ValueError('Opening must have a safe return option')
            dest=move(p,cmd[1].get(W))
        play(st,env,cmd)
        after=st[0].observation.players
        if event is None:
            if W not in after[1][2]:
                event=['dead',t+1,round(b,2)]
            elif dest in after[1][1].values():
                event=['deposited',t+1,round(b,2)]
        moves.append([cmd,[x[0] for x in after]])
        if i+1 in (5,10,20):
            stock=[p[0]+sum(c for _,c,_ in p[2].values()) for p in after]
            points[str(i+1)]=dict(margin=round(after[1][0]-after[0][0],2),stock=round(stock[1]-stock[0],2))
    return dict(start=start,mode=mode,changed=changed,event=event,points=points,log=moves)


if __name__=='__main__':
    folder,baseline,out=map(Path,sys.argv[1:])
    src=folder/'replays'/(DIRECT+'-1.json.gz')
    with ProcessPoolExecutor(5,initializer=init,initargs=(baseline,src)) as pool:
        rows=list(pool.map(task,[(t,m) for t in (254,257,262) for m in ('original','one','return')]))
    raw='\n'.join(json.dumps(r,separators=(',',':')) for r in rows)+'\n'
    (out/'redecision.jsonl.gz').write_bytes(gzip.compress(raw.encode(),mtime=0))
    for r in rows:
        print(r['start'],r['mode'],r['changed'],r['event'],r['points']['20'])

"""Geometry at and before loaded collisions, holding the other friendly orders fixed."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from common8 import *
from report8 import read,MOVES
from forks8 import advance
from opponent import _G7STEP,_G7D


def geometry(players,s,w,cmd,t):
    home=players[s][1]
    enemy=players[1-s]
    ours=players[s][2]
    pos,b,_=ours[w]
    dist=lambda q:min(int(_G7D[q,v]) for v in home.values())
    block={int(_G7STEP[p,MOVES.index(cmd.get(u))]) for u,(p,_,_) in ours.items() if u!=w}
    block.update(q for u,q in home.items() if u in cmd)
    danger={int(q) for p,c,k in enemy[2].values() if k=='COLLECTOR' and c<=b for q in _G7STEP[p]}
    safe=set(map(int,_G7STEP[pos]))-danger-set(enemy[1].values())
    free=safe-block
    dest=int(_G7STEP[pos,MOVES.index(cmd.get(w))])
    return dict(step=t,load=round(b,2),picked=dest,exposed=dest in danger,
                distance=dist(pos),safe=len(safe),free=len(free),
                progress=sum(dist(q)<dist(pos) for q in free),
                timely=sum(dist(q)<=298-t for q in free))


def inspect(task):
    game,s,selected=task
    st,env=benchmark.new_game(game['seed'],300)
    history=defaultdict(list)
    events=[]
    probes=[]
    for t,(cmd,cash) in enumerate(game['actions_and_post_cash']):
        players=st[0].observation.players
        if selected is not None:
            if t in selected:
                r=selected[t]
                action=r['branches'][r['indices']['parent']]['steps'][0][0][s]
                probes.append(geometry(players,s,r['worker'],action,t))
        else:
            for w,(_,b,k) in players[s][2].items():
                if k=='COLLECTOR':
                    history[w].append(geometry(players,s,w,cmd[s],t))
        assert advance(st,env,cmd)==cash
        if selected is None:
            for u,(_,b,k) in players[s][2].items():
                if b>=70 and u not in st[0].observation.players[s][2]:
                    events.append(dict(seed=game['seed'],seat=s,worker=u,recent=history[u][-4:]))
    return events,probes


def summary(cases):
    return dict(n=len(cases),threatened=sum(r['exposed'] for r in cases),
                no_safe=sum(r['safe']==0 for r in cases),
                occupied_only=sum(r['safe']>0 and not r['free'] for r in cases),
                free=sum(bool(r['free']) for r in cases),
                timely=sum(bool(r['timely']) for r in cases),
                closer=sum(bool(r['progress']) for r in cases))


def report(folder):
    tasks=[]
    roots=defaultdict(dict)
    for r in read(folder/'forks.jsonl.gz'):
        roots[r['seed'],r['seat']][r['turn']]=r
    for game in read(ARCH/'actions.jsonl.gz'):
        s=int(game['players'][1]['sha256']==G7)
        tasks.append((game,s,roots[game['seed'],s]))
    for game in read(folder/'actions.jsonl.gz'):
        s=int(game['players'][1]['sha256']!=G6)
        tasks.append((game,s,None))
    events,probes=[],[]
    with ProcessPoolExecutor(5) as pool:
        for e,p in pool.map(inspect,tasks):
            events.extend(e)
            probes.extend(p)
    main=json.loads((folder/'report.json').read_text())
    assert len(events)==main['arena']['all']['candidate']['dead']
    assert len(probes)==main['checks']['positions']
    locked=[e['recent'] for e in events if not e['recent'][-1]['free']]
    earlier=[seq[:-1] for seq in locked]
    # Count alternatives, excluding the chosen safe move itself.
    alternatives={}
    for horizon in (1,2,3):
        alternatives[str(horizon)]=sum(any(r['free']>int(not r['exposed']) for r in seq[-horizon:])
                                       for seq in earlier)
    return dict(different_safe=alternatives,parent_forks=summary(probes),deaths=summary([e['recent'][-1] for e in events]),
                locked=len(locked),earlier_safe=sum(any(r['free'] for r in seq) for seq in earlier),
                earlier_closer=sum(any(r['progress'] for r in seq) for seq in earlier),
                previous={str(i):summary([seq[-i] for seq in earlier if len(seq)>=i]) for i in (1,2,3)},
                events=events)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    record=report(folder)
    if '--verify' in sys.argv:
        assert record==json.loads((folder/'escape.json').read_text())
    else:
        write(folder/'escape.json',record)
    print({k:v for k,v in record.items() if k!='events'})

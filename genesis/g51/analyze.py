"""Audit a complete batch. Verify official cash at every step, including early losses."""
import collections
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import statistics
from pathlib import Path
import sys

from protocol import splits, TAG, REV, G4, ROOT, HERE
from environment import benchmark
from core import MOVES, STEP, np
from arena import engine_fingerprint
from zerosum_env.envs.carbon import carbon


def layout(ob):
    descriptor=[15,ob.full_carbon,[sorted(p[1].values()) for p in ob.players]]
    return hashlib.sha256(json.dumps(descriptor,separators=(',',':')).encode()).hexdigest()


def audit(item):
    game,candidate,*opponent=item
    baseline=opponent[0] if opponent else G4
    assert game['engine_sha256']==engine_fingerprint(carbon)
    assert {p['sha256'] for p in game['players']}=={baseline,candidate}
    seat=int(game['players'][1]['sha256']==candidate)
    st,env=benchmark.new_game(game['seed'],300)
    assert layout(st[0].observation)==game['layout_sha256']
    assert game['turns']==len(game['actions_and_post_cash'])
    assert game['status']!='engine_error'
    totals=[collections.Counter(),collections.Counter()]
    snapshots={}
    for t,(acts,cash) in enumerate(game['actions_and_post_cash'],1):
        before=st[0].observation.players
        homes={q:s for s,p in enumerate(before) for q in p[1].values()}
        for s,(p,cmd) in enumerate(zip(before,acts)):
            benchmark.validate_actions(cmd,p)
            st[s].action=cmd
            funds=p[0]
            workers=len(p[2])
            for uid in p[1]:
                if uid in cmd and funds>=30 and workers<10:
                    totals[s]['hiring']-=30
                    funds-=30
                    workers+=1
            # Collisions transfer all cargo to the surviving worker or the base.
            for uid,(q,load,role) in p[2].items():
                if role=='COLLECTOR':
                    dest=int(STEP[q,MOVES.index(cmd.get(uid,''))])
                    if dest in homes:
                        totals[homes[dest]]['bank']+=load
        carbon.compute_next_board(st,env)
        ob=st[0].observation
        assert cash==[p[0] for p in ob.players]
        for s,p in enumerate(ob.players):
            totals[s]['trees_net']=cash[s]-80-totals[s]['bank']-totals[s]['hiring']
            totals[s]['forest_turns']+=len(p[3])
            totals[s]['unproductive']+=int(not p[3] and not any(k=='COLLECTOR' for _,_,k in p[2].values()))
            for uid,(_,load,role) in before[s][2].items():
                if uid not in p[2]:
                    totals[s]['lost_load']+=load
                    totals[s]['dead_planters' if role=='PLANTER' else 'dead_collectors']+=1
        if t in (25,50,100,150,200,250,299) or t==game['turns']:
            snapshots[t]={k:round(totals[seat][k]-totals[1-seat][k],3)
                          for k in ('trees_net','bank','hiring','forest_turns','lost_load','dead_planters','dead_collectors')}
            snapshots[t]['margin']=round(cash[seat]-cash[1-seat],2)
    completed=game['status']=='completed'
    if completed:
        assert [p.reward for p in st]==game['scores']
        assert game['cash']==[p[0] for p in st[0].observation.players]
        assert game['turns']==299 or all(p.status!='ACTIVE' for p in st)
        a,b=game['scores']
        assert game['winner']==(None if a==b else int(b>a))
    return dict(seed=game['seed'],seat=seat,layout=game['layout_sha256'],turns=game['turns'],
                status=game['status'],win=game['winner']==seat,draw=game['winner'] is None,
                scores=game['scores'],cash=game['cash'],full=bool(completed and game['turns']==299),
                margin=round(game['cash'][seat]-game['cash'][1-seat],2) if completed else None,
                checkpoints=snapshots,totals=[dict(totals[i]) for i in (seat,1-seat)],players=game['players'])


def load_stage(folder,seeds,baseline=G4,tag=TAG,revision=REV):
    games=[json.loads(b) for b in gzip.open(folder/'actions.jsonl.gz')]
    spec=json.loads((folder/'schedule.json').read_bytes())
    assert spec['seeds']==seeds and spec['tag']==tag and spec['revision']==revision and spec['baseline']==baseline
    assert len(games)==2*len(seeds)
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(audit,[(game,spec['candidate']['sha256'],baseline) for game in games]))
    rows.sort(key=lambda r:(r['seed'],r['seat']))
    assert [(r['seed'],r['seat']) for r in rows]==sorted((s,i) for s in seeds for i in range(2))
    assert len({r['layout'] for r in rows})==len(seeds)
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['layout']==b['layout']
        a['counted']=b['counted']=a['full'] and b['full']
    return rows


def results(folder):
    train,test=splits(folder)
    training=[layout(benchmark.new_game(s,300)[0][0].observation) for s in train]
    rows=load_stage(folder,test)
    layouts={r['layout'] for r in rows}
    seen=set(training)
    for d in (HERE.parent/'evidence',HERE.parent/'g4'/'evidence',HERE.parent/'g5'/'evidence'):
        for p in d.rglob('actions.jsonl.gz'):
            seen.update(json.loads(b)['layout_sha256'] for b in gzip.open(p))
    seen.update(json.loads(b)['layout_sha256'] for b in gzip.open(ROOT/'experiments/orbit-v2/actions.jsonl.gz'))
    meta=json.loads((folder/'self.json').read_bytes())
    for batch in meta['history']:
        for seed in range(batch['seed0'],batch['seed0']+batch['games']):
            st,_=benchmark.new_game(seed,300)
            seen.add(layout(st[0].observation))
    for seed in range(633200000,633200096):
        seen.add(layout(benchmark.new_game(seed,300)[0][0].observation))
    assert len(layouts)==20 and not layouts&seen
    paired=[r for r in rows if r['counted']]
    points={}
    for t in (25,50,100,150,200,250,299):
        samples=[r['checkpoints'][t] for r in rows if t in r['checkpoints']]
        if samples:
            points[t]=dict(games=len(samples),**{k:round(statistics.mean(s[k] for s in samples),2) for k in samples[0]})
    def stats(group):
        return dict(games=len(group),wins=sum(r['win'] for r in group),draws=sum(r['draw'] for r in group),
                    mean_margin=round(statistics.mean(r['margin'] for r in group),2) if group else None)
    seats=[stats([r for r in paired if r['seat']==s]) for s in (0,1)]
    maps=sum(a['margin']+b['margin']>0 for a,b in zip(paired[::2],paired[1::2]))
    times=[]
    for s in (0,1):
        group=[r['players'][r['seat']^s] for r in rows]
        times.append(dict(mean_ms=round(1000*sum(p['total_act_seconds'] for p in group)/sum(p['calls'] for p in group),2),
                    max_ms=round(1000*max(p['max_act_seconds'] for p in group),2),slow=sum(p['slow_steps'] for p in group)))
    criteria=(len(paired)==40 and stats(paired)['wins']>=27 and all(a['wins']>10 for a in seats)
              and maps>=15 and stats(paired)['mean_margin']>0 and times[0]['slow']==0)
    summary=dict(every_game=dict(games=len(rows),wins=sum(r['win'] for r in rows),draws=sum(r['draw'] for r in rows),
               early=sum(r['turns']<299 and r['status']=='completed' for r in rows),
               faults=sum(r['status']!='completed' for r in rows)),paired=stats(paired),seats=seats,
               positive_maps=maps,time=times,stable=criteria)
    return dict(summary=summary,checkpoints=points,rows=rows,opening_layouts=training)


if __name__=='__main__':
    path=Path(sys.argv[1])
    result=results(path)
    data=json.dumps(result,indent=2)+'\n'
    if '--verify' in sys.argv:
        assert data==(path/'results.json').read_text()
    else:
        (path/'results.json').write_text(data)
    print(result['summary'])
    for t,row in result['checkpoints'].items():
        print(t,row['games'],row['margin'],row['bank'],row['trees_net'])

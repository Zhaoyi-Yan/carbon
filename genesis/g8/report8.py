"""Replay every short branch, compare paired changes and audit loaded carriers in the arena."""
from common8 import *
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import numpy as np
from opponent import _G7STEP,_G7D
from forks8 import advance
from zerosum_env.envs.carbon import idgen

MOVES=(None,'UP','RIGHT','DOWN','LEFT')


def read(path):
    return [json.loads(s) for s in gzip.open(path)]


def audit_branch(st,env,s,branch):
    assert len(branch['steps'])==20
    state=deepcopy(st)
    initial=st[0].observation.players
    start=initial[s][0]-initial[1-s][0]
    bank=lost=enemy_lost=0.
    for n,(commands,cash) in enumerate(branch['steps'],1):
        before=state[0].observation.players
        homes={p:i for i,r in enumerate(before) for p in r[1].values()}
        assert advance(state,env,commands)==cash
        after=state[0].observation.players
        for j in (s,1-s):
            for uid,(p,b,k) in before[j][2].items():
                q=_G7STEP[p,MOVES.index(commands[j].get(uid))]
                if q in homes:
                    bank+=b if homes[q]==s else -b
                if uid not in after[j][2]:
                    if j==s:
                        lost+=b
                    else:
                        enemy_lost+=b
        if n in (1,10,20):
            cp=branch['checkpoints'][str(n)]
            assert abs(cp['bank']-bank)<.0006 and abs(cp['lost']-lost)<.0006
            assert abs(cp['enemy_lost']-enemy_lost)<.0006
            assert abs(cp['margin']-(cash[s]-cash[1-s]-start))<.0006


def audit_prefix(task):
    game,rows=task
    seat=int(game['players'][1]['sha256']==G7)
    st,env=benchmark.new_game(game['seed'],300)
    indexed={r['turn']:r for r in rows}
    assert len(indexed)==len(rows)
    for t,(orders,cash) in enumerate(game['actions_and_post_cash']):
        if t in indexed:
            r=indexed[t]
            assert r['layout']==game['layout_sha256'] and r['seat']==seat
            assert r['cargo']==st[0].observation.players[seat][2][r['worker']][1]>=70
            assert set(r['indices'])==set(MODES)
            ids=dict(idgen._id_dict)
            for branch in r['branches']:
                assert branch['steps'][0][0][1-seat]==orders[1-seat]
                idgen.reset()
                idgen._id_dict.update(ids)
                audit_branch(st,env,seat,branch)
            idgen.reset()
            idgen._id_dict.update(ids)
        assert advance(st,env,orders)==cash
    return len(rows)


def exposure(game):
    s=int(game['players'][1]['sha256']!=G6)
    assert game['players'][1-s]['sha256']==G6
    result=[Counter(),Counter()]
    st,env=benchmark.new_game(game['seed'],300)
    for t,(orders,cash) in enumerate(game['actions_and_post_cash']):
        before=st[0].observation.players
        assert advance(st,env,orders)==cash
        after=st[0].observation.players
        for i in (s,1-s):
            counts=result[i]
            for u,(p,b,k) in before[i][2].items():
                if k!='COLLECTOR' or b<70:
                    continue
                counts['heavy_turns']+=1
                counts['cargo_turns']+=b
                contact=any(j=='COLLECTOR' and c<=b and _G7D[p,q]<=2
                            for q,c,j in before[1-i][2].values())
                counts['contact']+=int(contact)
                if u not in after[i][2]:
                    counts['dead']+=1
                    counts['lost_load']+=b
                    counts['big']+=int(b>=200)
                    counts['contact_dead']+=int(contact)
                q=_G7STEP[p,MOVES.index(orders[i].get(u))]
                if q in before[i][1].values():
                    counts['home']+=b
    return dict(seed=game['seed'],seat=s,candidate=dict(result[s]),baseline=dict(result[1-s]))


def summarize(rows):
    def branch(row,key):
        return row['branches'][row['indices'][key]]
    result={}
    for mode in MODES:
        info=Counter()
        for r in rows:
            trace=r['trace'][mode]
            for k in ('stress','cutoff','tail','risk_cells','escape','nodes','depth'):
                info[k]+=trace[k]
            info['changed']+=int(r['indices'][mode]!=r['indices']['parent'])
            def move(m):
                return branch(r,m)['steps'][0][0][r['seat']].get(r['worker'])
            info['carrier_changed']+=int(move(mode)!=move('parent'))
        item={'counts':dict(info)}
        for n in ('1','10','20'):
            deltas=[]
            for r in rows:
                def cp(k):
                    return branch(r,k)['checkpoints'][n]
                deltas.append({k:x-cp('parent')[k] for k,x in cp(mode).items()})
            summary={k:round(float(np.mean([z[k] for z in deltas])),4) for k in deltas[0]}
            summary.update(better=sum(z['margin']>.001 for z in deltas),worse=sum(z['margin']<-.001 for z in deltas))
            item[n]=summary
        result[mode]=item
    return result


def arena_stats(rows):
    def stats(subset):
        summary={}
        for k in ('candidate','baseline'):
            total=sum((Counter(r[k]) for r in subset),Counter())
            summary[k]=dict(total,dead_per_1000=round(1000*total['dead']/total['heavy_turns'],4),
                            lost_per_game=round(total['lost_load']/len(subset),3),
                            banked_per_game=round(total['home']/len(subset),3))
        return summary
    return dict(all=stats(rows),seats=[stats([r for r in rows if r['seat']==s]) for s in (0,1)],rows=rows)


def report(folder):
    spec=json.loads((folder/'schedule.json').read_text())
    assert spec['fork_source']==digest(ARCH/'actions.jsonl.gz')
    roots=read(folder/'forks.jsonl.gz')
    old=read(ARCH/'actions.jsonl.gz')
    arena=read(folder/'actions.jsonl.gz')
    assert len(old)==len(arena)==40 and len(set(spec['layouts']))==20
    assert set(g['layout_sha256'] for g in arena)==set(spec['layouts'])
    cases=defaultdict(list)
    for r in roots:
        cases[r['seed'],r['seat']].append(r)
    with ProcessPoolExecutor(5) as pool:
        verified=sum(pool.map(audit_prefix,[(g,cases[g['seed'],int(g['players'][1]['sha256']==G7)]) for g in old]))
        assert verified==len(roots)
        counts=list(pool.map(exposure,arena))
    checks=dict(positions=verified,unique_branches=sum(len(r['branches']) for r in roots),
                layouts=len(set(r['layout'] for r in roots)),seats=[sum(r['seat']==s for r in roots) for s in (0,1)])
    return dict(checks=checks,roots=summarize(roots),arena=arena_stats(sorted(counts,key=lambda r:(r['seed'],r['seat']))))


if __name__=='__main__':
    folder=Path(sys.argv[1])
    r=report(folder)
    if '--verify' in sys.argv:
        assert r==json.loads((folder/'report.json').read_bytes())
    else:
        write(folder/'report.json',r)
    print(r['checks'],r['roots'],r['arena']['all'])

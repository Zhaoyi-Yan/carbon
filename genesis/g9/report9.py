"""Verify every prefix, branch and arena move. Exclude depot mergers from cargo losses."""
from common9 import *
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import numpy as np
from opponent import _G7STEP as STEP, _G7D as DIST
from forks9 import advance
from zerosum_env.envs.carbon import idgen

MOVES=(None,'UP','RIGHT','DOWN','LEFT')


def read(path):
    return [json.loads(s) for s in gzip.open(path)]


def audit_branch(st,env,s,branch,t):
    horizon=min(20,299-t)
    assert len(branch['steps'])==horizon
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
                q=STEP[p,MOVES.index(commands[j].get(uid))]
                if q in homes:
                    bank+=b if homes[q]==s else -b
                elif uid not in after[j][2]:
                    if j==s:
                        lost+=b
                    else:
                        enemy_lost+=b
        if n in (1,10,horizon):
            cp=branch['checkpoints'][str(n)]
            assert abs(cp['bank']-bank)<.0006 and abs(cp['lost']-lost)<.0006
            assert abs(cp['enemy_lost']-enemy_lost)<.0006
            assert abs(cp['margin']-(cash[s]-cash[1-s]-start))<.0006


def audit_prefix(task):
    game,rows=task
    seat=int(game['players'][1]['sha256']!=G6)
    assert game['players'][1-seat]['sha256']==G6
    st,env=benchmark.new_game(game['seed'],300)
    indexed={r['turn']:r for r in rows}
    assert len(indexed)==len(rows) and {289,297,298}<=set(indexed)
    for t,(orders,cash) in enumerate(game['actions_and_post_cash']):
        if t in indexed:
            r=indexed[t]
            assert r['layout']==game['layout_sha256'] and r['seat']==seat
            w=r['worker']
            if w:
                assert r['cargo']==st[0].observation.players[seat][2][w][1]
            assert (t>=289 or r['cargo']>=80) and set(r['indices'])==set(MODES)
            assert set(r['indices'].values())==set(range(len(r['branches'])))
            ids=dict(idgen._id_dict)
            for branch in r['branches']:
                assert branch['steps'][0][0][1-seat]==orders[1-seat]
                idgen.reset()
                idgen._id_dict.update(ids)
                audit_branch(st,env,seat,branch,t)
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
            c=result[i]
            homes=before[i][1].values()
            arrivals=Counter()
            if t==225:
                c['late_cash']=-before[i][0]
                c['cargo225']=sum(b for p,b,k in before[i][2].values())
            for u,(p,b,k) in before[i][2].items():
                if k!='COLLECTOR' or not b:
                    continue
                q=STEP[p,MOVES.index(orders[i].get(u))]
                if q in homes:
                    arrivals[q]+=1
                    c['sent']+=1
                    c['bank']+=b
                    if t>=225:
                        c['late_sent']+=1
                        c['late_bank']+=b
                    if t>=297:
                        c['last_bank']+=b
                    if u not in after[i][2]:
                        c['merged_load']+=b
                if b<80:
                    continue
                c['heavy_turns']+=1
                contact=any(j=='COLLECTOR' and load<=b and DIST[p,r]<=2
                            for r,load,j in before[1-i][2].values())
                c['contact']+=int(contact)
                if u not in after[i][2] and q not in homes:
                    c['dead']+=1
                    c['lost_load']+=b
                    c['big']+=int(b>=200)
                    c['contact_dead']+=int(contact)
                    if t>=225:
                        c['late_lost']+=b
                if q in homes:
                    c['heavy_bank']+=b
            c['shared']+=sum(n>1 for n in arrivals.values())
            c['additional']+=sum(n-1 for n in arrivals.values())
    for i in (s,1-s):
        result[i]['late_cash']+=after[i][0]
        result[i]['stranded']=sum(b for p,b,k in after[i][2].values())
    return dict(seed=game['seed'],seat=s,candidate=dict(result[s]),baseline=dict(result[1-s]))


def summarize(rows):
    def branch(row,key):
        return row['branches'][row['indices'][key]]
    result={}
    for mode in MODES:
        info=Counter()
        for r in rows:
            trace=r['trace'][mode]
            for k in ('proposals','returns','mining','exits','paths','ambushes','pressure','shared','settled','nodes','depth'):
                info[k]+=trace[k]
            info['changed']+=int(r['indices'][mode]!=r['indices']['G6'])
            def move(m):
                return branch(r,m)['steps'][0][0][r['seat']].get(r['worker'])
            info['carrier_changed']+=int(move(mode)!=move('G6'))
        item={'counts':dict(info),'n':len(rows)}
        for n in branch(rows[0],'G6')['checkpoints']:
            deltas=[]
            for r in rows:
                def cp(k):
                    return branch(r,k)['checkpoints'][n]
                deltas.append({k:x-cp('G6')[k] for k,x in cp(mode).items()})
            summary={k:round(float(np.mean([z[k] for z in deltas])),4) for k in deltas[0]}
            summary.update(better=sum(z['margin']>.001 for z in deltas),worse=sum(z['margin']<-.001 for z in deltas))
            item[n]=summary
        result[mode]=item
    return result


def arena_stats(rows):
    def stats(subset):
        summary={}
        for k in ('candidate','baseline'):
            total=Counter()
            for row in subset:
                total.update(row[k])
            summary[k]=dict(total,dead_per_1000=round(1000*total['dead']/max(1,total['heavy_turns']),4))
        fields=set(summary['candidate']) | set(summary['baseline'])
        summary['per_game_diff']={k:round((summary['candidate'].get(k,0)-summary['baseline'].get(k,0))/len(subset),3)
                                  for k in sorted(fields) if k!='dead_per_1000'}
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
    assert all(set(p['sha256'] for p in g['players'])=={G6,spec['candidate']['sha256']} for g in arena)
    cases=defaultdict(list)
    for r in roots:
        cases[r['seed'],r['seat']].append(r)
    with ProcessPoolExecutor(5) as pool:
        verified=sum(pool.map(audit_prefix,[(g,cases[g['seed'],int(g['players'][1]['sha256']!=G6)]) for g in old]))
        assert verified==len(roots)
        counts=list(pool.map(exposure,arena))
    checks=dict(positions=verified,unique_branches=sum(len(r['branches']) for r in roots),
                layouts=len(set(r['layout'] for r in roots)),seats=[sum(r['seat']==s for r in roots) for s in (0,1)])
    groups={'heavy':[r for r in roots if r['turn']<289]}
    groups.update({str(t):[r for r in roots if r['turn']==t] for t in spec['terminal']})
    return dict(checks=checks,roots={k:summarize(group) for k,group in groups.items()},
                arena=arena_stats(sorted(counts,key=lambda r:(r['seed'],r['seat']))))


if __name__=='__main__':
    folder=Path(sys.argv[1])
    r=report(folder)
    if '--verify' in sys.argv:
        assert r==json.loads((folder/'report.json').read_bytes())
    else:
        write(folder/'report.json',r)
    print(r['checks'])

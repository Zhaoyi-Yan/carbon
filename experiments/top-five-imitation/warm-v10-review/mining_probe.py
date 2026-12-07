"""A one-turn mining alternative, followed to terminal with independent reactive players."""
import collections
import gzip
import hashlib
import json
import statistics
import sys
from pathlib import Path

from forks import HERE, ROOT, load_strategy, new_game, encoder, observe, archive_state, rollout, advance


def opportunity(m, obs, cfg, actions, allow_wait):
    side,t=obs['player'],obs['step']
    if not 24<=t<=248:
        return []
    own,enemy=obs['players'][side],obs['players'][1-side]
    occupied=set(own[1].values())|set(enemy[1].values())|{p for pl in (own,enemy) for p,age in pl[3].values()}
    landings={k:int(m._CT_STEP[p,m.WIDX.get(actions.get(k),0)]) for k,(p,c,r) in own[2].items()}
    rate=max(0,cfg.get('initialCollectRate',.3)-sum(role=='COLLECTOR' for _,_,role in own[2].values())*cfg.get('collectDecreaseRate',0))
    options=[]
    for uid,(p,c,role) in own[2].items():
        if role!='COLLECTOR' or c>40 or p in occupied or (landings[uid]==p and not allow_wait):
            continue
        expected=float(obs['carbon'][p])*rate
        if expected<16 or any(q==p for k,q in landings.items() if uid!=k):
            continue
        if any(m._CT_DIST[p,q] <= (3 if r=='COLLECTOR' and load>=100 else 2)
               for q,load,r in enemy[2].values()):
            continue
        home=list(own[1].values())
        if m._CT_DIST[p,home].min()>6 or landings[uid] in set(home):
            continue
        if c>0 and m._CT_DIST[landings[uid],home].min()<m._CT_DIST[p,home].min():
            continue
        options.append((expected,uid,p))
    return sorted(options,reverse=True)


def demonstrations(m,cache):
    splits=json.loads((HERE.parent/'splits.json').read_text())
    sources=json.loads((HERE.parent/'sources.json').read_text())['games']
    files={(r['id'],r['game']):r for r in sources}
    stats=collections.defaultdict(collections.Counter)
    for row in splits:
        if row['fold']!='test':continue
        r=files[row['id'],row['game']]
        raw=(cache/r['file']).read_bytes();assert hashlib.sha256(raw).hexdigest()==r['sha256']
        g=json.loads(gzip.decompress(raw));side=row['seat']
        for f,f2 in zip(g['steps'],g['steps'][1:]):
            o=dict(f[0]['observation'],player=side,carbon=f[side]['observation']['carbon'])
            act=f2[side]['action'] or {}
            for _,uid,_ in opportunity(m,o,g['configuration'],act,True):
                stats[row['style']]['eligible']+=1
                stats[row['style']]['stayed']+=not act.get(uid)
    return stats


def main(work,cache):
    m=load_strategy('mine_forks',work/'v10.py')
    assert hashlib.sha256((work/'v10.py').read_bytes()).hexdigest()=='11bd5b59d440bc41a201a55ca1b803328665440fd1ff3215d36f505ab78560b5'
    result=[];positions=[];coverage=collections.Counter()
    with gzip.open(HERE.parent/'warm-v10/screen-0.jsonl.gz') as stream:
        for line in stream:
            g=json.loads(line);side=next(s for s,pl in enumerate(g['players']) if pl['sha256'].startswith('11bd5b59'))
            state,env=new_game(g['seed'],300);cfg=dict(env.configuration)
            tr=[m.BeliefTracker(m._Bel,s) for s in (0,1)]
            old=None;periods=set()
            for t,(joint,cash) in enumerate(g['actions_and_post_cash']):
                obs=[observe(state,s,t) for s in (0,1)]
                ps=state[0].observation.players
                for s in (0,1):encoder(m,obs[s],cfg,tr[s],old,False)
                choices=opportunity(m,obs[side],cfg,joint[side],True)
                coverage['eligible_worker_turns']+=len(choices)
                coverage['stays']+=sum(not joint[side].get(uid) for _,uid,_ in choices)
                actions=[v for v in choices if joint[side].get(v[1])]
                period=int(t>=135)
                if actions and period not in periods:
                    periods.add(period)
                    expected,uid,p=actions[0]
                    snap=archive_state(state)
                    alt=[dict(a) for a in joint];alt[side].pop(uid)
                    positions.append(dict(seed=g['seed'],side=side,step=t,uid=uid,expected=round(expected,2)))
                    for salt in (0,23981):
                        out=[rollout(m,snap,cfg,old,tr,action,side,t,g['seed']+salt,terminal=True) for action in (joint,alt)]
                        rows={k:(out[1][k]-out[0][k]).round(2).tolist() for k in (1,10,20) if k in out[0] and k in out[1]}
                        result.append(dict(seed=g['seed'],side=side,step=t,salt=salt,delta=rows,
                                    terminal=[round(v['final'],2) for v in out]))
                    from close_replay import restore
                    state,env=restore(snap,cfg)
                for s in (0,1):tr[s].set_actions(ps,joint[s])
                advance(state,env,joint);old=ps
                assert all(abs(p[0]-c)<.005 for p,c in zip(state[0].observation.players,cash))
    expert=demonstrations(m,cache)
    flips=[r['terminal'] for r in result]
    summary=dict(positions=len(positions),pairs=len(result),coverage=coverage,expert_test=expert,
        gained=sum(a<=0<b for a,b in flips),lost=sum(b<=0<a for a,b in flips),
        base_wins=sum(a>0 for a,b in flips),alternative_wins=sum(b>0 for a,b in flips),
        mean_margin_change=round(statistics.mean(b-a for a,b in flips),2))
    for h in (1,10,20):
        v=[r['delta'][h] for r in result if h in r['delta']]
        summary[h]=dict(n=len(v),mean_cash=round(statistics.mean(x[0] for x in v),2),mean_cargo=round(statistics.mean(x[1] for x in v),2))
    (HERE/'mining-probe.json').write_text(json.dumps(dict(summary=summary,positions=positions,branches=result),indent=2)+'\n')
    print(summary)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))

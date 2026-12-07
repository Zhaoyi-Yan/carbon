"""Paired action substitutions at identical v10 observations with reactive continuations."""
import argparse
import copy
import gzip
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np

from ledger import HERE, ROOT, new_game
from benchmark import load_strategy, observe, validate_actions
from close_replay import archive_state, restore
from probe import advance


def encoder(m, obs, cfg, tracker, old, need):
    ps,side,t=obs['players'],obs['player'],obs['step']
    est,known=tracker.step(ps,t,obs['carbon'])
    est,known=m._sense_tree_carbon(tracker.bel,obs,cfg,old,est,known)
    if need:
        return m._quant(m.encode(ps,t,side,est,known,old))


def heads(m, x, units):
    flat=x.reshape(54,225)
    boards=[flat[channels][:,inverse].reshape(54,15,15) for _,inverse,_,channels in m._V5_ROTATIONS]
    hid=m._net()(np.stack(boards).astype(np.float32),20,hidden=True)
    out={}
    for uid,p in units:
        scores=[]
        for i,(cells,_,actions,_) in enumerate(m._V5_ROTATIONS):
            z=hid[i,cells[p]] @ m._HUNTER_WEIGHTS[:-1]+m._HUNTER_WEIGHTS[-1]
            scores.append(z[actions])
        out[uid]=np.mean(scores,axis=0)
    return out


def assets(state,side):
    players=state[0].observation.players
    def values(p):
        return np.array([p[0],sum(w[1] for w in p[2].values()),len(p[2]),len(p[3])])
    return values(players[side])-values(players[1-side])


def rollout(m, root, config, past, trackers, joint, side, tick, seed, terminal=False):
    state,env=restore(root,config)
    trackers=copy.deepcopy(trackers)
    result={}
    for offset in range(299-tick if terminal else min(20,299-tick)):
        t=tick+offset
        ps=state[0].observation.players
        if offset:
            obs=[observe(state,s,t) for s in (0,1)]
            x=np.stack([encoder(m,obs[s],config,trackers[s],past,True) for s in (0,1)])
            lw,lb,_=m._net()(x.astype(np.float32),20)
            joint=[m._sample(ps,s,lw[s],lb[s],np.random.RandomState((seed+47*t+s)%2**32),t)
                   for s in (0,1)]
        for s in (0,1):
            validate_actions(joint[s],ps[s])
            trackers[s].set_actions(ps,joint[s])
        advance(state,env,joint)
        past=ps
        if offset+1 in (1,5,10,20):
            result[offset+1]=assets(state,side)
        if t + 1 == 299 or any(st.status!='ACTIVE' for st in state):
            if terminal:
                final = [st.reward for st in state]
                result['final'] = float(final[side] - final[1-side])
            break
    return result


def main(work):
    m=load_strategy('fork_hunter',HERE/'submission.py')
    # The staged policy uses v10's original net in continuations.
    all_cases=[]
    for name,archive in [('eight','warm-v10/screen-0.jsonl.gz'),('earlier','vs-v10/standard.jsonl.gz')]:
        with gzip.open(HERE.parent/archive) as f:
            games=[json.loads(line) for line in f]
        for r in games:
            side=next(s for s,p in enumerate(r['players']) if p['sha256']==
                      '11bd5b59d440bc41a201a55ca1b803328665440fd1ff3215d36f505ab78560b5')
            seed=r['seed'];state,env=new_game(seed,300);cfg=dict(env.configuration)
            trs=[m.BeliefTracker(m._Bel,s) for s in (0,1)]
            old=None;last=-20;forks=0
            for t,(acts,cash) in enumerate(r['actions_and_post_cash']):
                ps=state[0].observation.players
                units=m._hunter_context(ps[side],ps[1-side]) if 12<=t<=270 else []
                obs=[observe(state,s,t) for s in (0,1)]
                x=[encoder(m,obs[s],cfg,trs[s],old,units and s==side) for s in (0,1)]
                modified=None
                if units:
                    hint=heads(m,x[side],units)
                    modified=m._hunter_offer(obs[side],acts[side],{},hint,old)
                if modified is not None:
                    snap=archive_state(state)
                    alternative=list(acts);alternative[side]=modified
                    uid=next(k for k in ps[side][2] if modified.get(k)!=acts[side].get(k))
                    result=dict(panel=name,seed=seed,side=side,t=t,uid=uid)
                    trial=t-last>=20 and forks<4
                    if trial:
                        last=t;forks+=1
                        both=[rollout(m,snap,cfg,old,trs,joint,side,t,seed) for joint in (acts,alternative)]
                        result['reactive_delta']={k:(both[1][k]-both[0][k]).round(2).tolist()
                                                  for k in both[0].keys() & both[1].keys()}
                    for joint in (alternative,acts):
                        temp,other=restore(snap,cfg);advance(temp,other,joint)
                        if joint is alternative:
                            alt_assets=assets(temp,side)
                        else:
                            result['one_step']=(alt_assets-assets(temp,side)).round(2).tolist()
                    all_cases.append(result)
                    state,env=restore(snap,cfg)
                for s in (0,1):
                    trs[s].set_actions(ps,acts[s])
                advance(state,env,acts);old=ps
                assert all(abs(p[0]-c)<.005 for p,c in zip(state[0].observation.players,cash))
    summary={}
    for panel in ('eight','earlier'):
        cases=[r for r in all_cases if r['panel']==panel]
        result={'offers':len(cases),'one_step':np.mean([r['one_step'] for r in cases],axis=0).round(2).tolist() if cases else None}
        for h in (1,5,10,20):
            samples=[r['reactive_delta'][h] for r in cases if h in r.get('reactive_delta',{})]
            if samples:
                result[h]={'n':len(samples),'mean':np.mean(samples,axis=0).round(2).tolist(),
                           'cash_plus_cargo_positive':sum(x[0]+x[1]>0 for x in samples),
                           'cash_plus_cargo_negative':sum(x[0]+x[1]<0 for x in samples)}
        summary[panel]=result
    (HERE/'forks.json').write_text(json.dumps(dict(fields=['cash_margin','cargo_margin','worker_margin','tree_margin'],summary=summary,cases=all_cases),indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    main(p.parse_args().work)

"""Two-step matched counterfactuals. Only the planter order is changed."""
import collections
import gzip
import json
import statistics
import sys
from pathlib import Path

from ledger import HERE, ROOT, carbon, new_game
from benchmark import observe
from close_replay import archive_state, restore
from capture import _seize_offer, _seize_action


def advance(state, env, joint):
    for s, a in zip(state, joint):
        s.action = a
    carbon.compute_next_board(state, env)


def values(state, s, tid):
    ps = state[0].observation.players
    gap = lambda f: f(ps[s])-f(ps[1-s])
    return [gap(lambda p:p[0]), gap(lambda p:sum(w[1] for w in p[2].values())),
            gap(lambda p:len(p[2])), gap(lambda p:len(p[3])), int(tid in ps[s][3])]


def probe():
    base = HERE.parent/'warm-v10'
    sha = json.loads((base/'training.json').read_text())['candidate_sha256']
    cases = []
    with gzip.open(base/'screen-0.jsonl.gz') as file:
        for line in file:
            r = json.loads(line)
            state, env = new_game(r['seed'], 300)
            cfg = dict(env.configuration)
            history = r['actions_and_post_cash']
            for t, (joint, cash) in enumerate(history):
                for s in (0,1):
                    ob = observe(state, s, t)
                    offer = _seize_offer(ob,cfg,joint[s])
                    if offer is None:
                        continue
                    _, uid, a, q, buy = offer
                    tid = next(k for k,(p,age) in ob['players'][1-s][3].items() if p == q)
                    snap = archive_state(state)
                    control, env0 = restore(snap,cfg)
                    advance(control,env0,joint)
                    if a:
                        advance(control,env0,history[t+1][0])
                    expected_cash = history[t+bool(a)][1]
                    assert all(abs(p[0]-c)<.005 for p,c in zip(control[0].observation.players, expected_cash))
                    other, env1 = restore(snap,cfg)
                    changed = list(joint)
                    changed[s] = _seize_action(ob,cfg,joint[s])
                    advance(other,env1,changed)
                    if a:
                        second = [dict(act) for act in history[t+1][0]]
                        # Evaluate the stated two-action plan under the observed replies.
                        second[s].pop(uid,None)
                        advance(other,env1,second)
                    delta = [round(x-y,2) for x,y in zip(values(other,s,tid),values(control,s,tid))]
                    cases.append(dict(seed=r['seed'],seat=s,player='warm' if r['players'][s]['sha256']==sha else 'v10',
                                      step=t,uid=uid,tree=tid,kind='approach' if a else 'capture',delta=delta))
                    state, env = restore(snap,cfg)
                advance(state,env,joint)
                assert all(abs(p[0]-c)<.005 for p,c in zip(state[0].observation.players,cash))
    out = {'order':['cash_margin','cargo_margin','worker_margin','tree_margin','target_owned'],
           'cases':cases,'summary':{}}
    for label in ('warm','v10','all'):
        part = [c for c in cases if label=='all' or c['player']==label]
        out['summary'][label] = dict(n=len(part),kinds=dict(collections.Counter(c['kind'] for c in part)),
            maps=len({c['seed'] for c in part}),
            mean=[round(statistics.mean(v),2) for v in zip(*(c['delta'] for c in part))])
    (HERE/'probe.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['summary'])


if __name__=='__main__':
    probe()

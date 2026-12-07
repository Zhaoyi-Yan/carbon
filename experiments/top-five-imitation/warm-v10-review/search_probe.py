"""At the same historical roots toggle just the new proposal and fix search width/depth."""
import copy
import gzip
import json
import sys

from ledger import HERE, ROOT, new_game
from probe import advance
sys.path.insert(0, str(ROOT/'experiments/v7'))
from preempt_tree_probe import model, chooser, budget
from benchmark import observe, validate_actions
from close_replay import archive_state, restore
from zerosum_env.envs.carbon import idgen


def run():
    rows, coverage = [], []
    candidate = HERE/'submission.py'
    for name, archive in [('eight','warm-v10/screen-0.jsonl.gz'),('earlier','vs-v10/standard.jsonl.gz')]:
        with gzip.open(HERE.parent/archive) as f:
            for line in f:
                r=json.loads(line)
                side=next(s for s,p in enumerate(r['players']) if p['sha256'].startswith('11bd5b59'))
                last_test = -20
                tested = 0
                coverage_row = dict(panel=name, seed=r['seed'], side=side, called=0, suggested=0)
                coverage.append(coverage_row)
                m=model(candidate,'fixed_hunt',True)
                original_offer=m._hunter_offer
                st,env=new_game(r['seed'],300)
                cfg={k:v for k,v in env.configuration.items() if k!='randomSeed'}
                for t,(joint,cash) in enumerate(r['actions_and_post_cash']):
                    obs=observe(st,side,t)
                    # Probe the actual root input before tactical postprocessing, preserving
                    # identical history for the enabled and disabled search.
                    initial = copy.deepcopy((m._ST, m._FC_HISTORY))
                    saved_ids = dict(idgen._id_dict)
                    proposal = []
                    def record_root(o, cfg, est, action, work, base, prev, t0, home=()):
                        locked = {uid: action.get(uid) for uid in home} if m._S_HOMEFIX else {}
                        locked.update(m._r6_early_locks(o, action, work) or {})
                        offer = original_offer(o, action, locked, m._ST.get('hunter_hints'), prev)
                        coverage_row['called'] += 1
                        if offer is not None:
                            proposal.append(offer)
                            coverage_row['suggested'] += 1
                        return action
                    budget(m,False)
                    m._search=record_root
                    chooser(m,obs,cfg,r['seed'])
                    teacher_memory=(m._ST,m._FC_HISTORY)
                    idgen._id_dict.clear();idgen._id_dict.update(saved_ids)
                    if proposal and t-last_test>=20 and tested<4:
                        last_test=t
                        tested+=1
                        m._ST,m._FC_HISTORY=initial
                        snapshot=archive_state(st)
                        memory=copy.deepcopy((m._ST,m._FC_HISTORY))
                        final=[];offered=[];searched=[];errors=[];inspections=[]
                        for enabled in (False,True):
                            m._ST,m._FC_HISTORY=copy.deepcopy(memory)
                            def alternative(*args):
                                if enabled:
                                    base_act=args[1]; hints=args[3] or {}
                                    inspections.append(dict(hints=len(hints), root_equals_final=base_act==joint[side],
                                           hinted_workers_with_different_action=sum(base_act.get(k)!=joint[side].get(k) for k in hints)))
                                action=original_offer(*args) if enabled else None
                                if action is not None:offered.append(action)
                                return action
                            m._hunter_offer=alternative
                            def search(*args,**kwargs):
                                try:
                                    action=m.search_full(*args,**kwargs)
                                    searched.append(action)
                                    return action
                                except Exception as exc:
                                    errors.append(type(exc).__name__)
                                    raise
                            budget(m,True);m._search=search
                            action=chooser(m,obs,cfg,r['seed'])
                            validate_actions(action,obs['players'][side]);final.append(action)
                            st,env=restore(snapshot,env.configuration)
                        m._ST,m._FC_HISTORY=memory
                        m._hunter_offer=original_offer
                        rows.append(dict(panel=name,seed=r['seed'],side=side,t=t,offered=bool(offered),
                                         search_selected=bool(offered and len(searched)==2 and searched[-1]==offered[-1]),
                                         final_changed=final[0]!=final[1],inspections=inspections,search_returns=len(searched),errors=errors))
                    m._ST,m._FC_HISTORY=teacher_memory
                    m._ST['tr'].set_actions(obs['players'],joint[side])
                    idgen._id_dict.clear();idgen._id_dict.update(saved_ids)
                    advance(st,env,joint)
                    assert all(abs(p[0]-c)<.005 for p,c in zip(st[0].observation.players,cash))
    out={}
    for panel in ('eight','earlier'):
        data=[r for r in rows if r['panel']==panel]
        out[panel]={k:sum(r[k] for r in data) for k in ('offered','search_selected','final_changed')}
        out[panel].update(n=len(data),errors=sum(len(r['errors']) for r in data), eligible_calls=sum(len(r['inspections']) for r in data), active_search_returns=sum(r['search_returns'] for r in data), root_turns=sum(v['called'] for v in coverage if v['panel']==panel), suggested=sum(v['suggested'] for v in coverage if v['panel']==panel))
    (HERE/'search-probe.json').write_text(json.dumps(dict(summary=out,coverage=coverage,roots=rows),indent=2)+'\n')
    print(out)

if __name__=='__main__':
    run()

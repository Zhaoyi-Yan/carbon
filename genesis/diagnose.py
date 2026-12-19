"""Postmortem only. Actual opponent commands never enter proposal generation."""
from collections import Counter
from pathlib import Path
import json
import sys
import gzip

from policy import np, History, DST, load_net, torch
from search import choose, commands, proposals, describe
from escape import guarded_proposals
from build import HERE, BASE
sys.path.insert(0,str(HERE.parent))
import benchmark
benchmark.configure_engine()
from zerosum_env.envs.carbon import carbon


def analyze(folder,models):
    torch.set_num_threads(1)
    schedule=json.loads((folder/'schedule.json').read_text())
    net=load_net((models/'g1.npz').read_bytes())
    with np.load(models/'ranker.npz') as data:
        weights=dict(data)
    propose=guarded_proposals if schedule.get('variant') in ('escape','recovery') else proposals
    events=[]
    results=[]
    for line in gzip.open(folder/'actions.jsonl.gz'):
        game=json.loads(line)
        side=int(game['players'][0]['sha256']==BASE)
        seed=game['seed']
        assert game['players'][side]['sha256']==schedule['candidate']['sha256']
        state,env=benchmark.new_game(seed,300)
        h=History()
        counts=[Counter(),Counter()]
        for t,(actions,cash) in enumerate(game['actions_and_post_cash']):
            view=benchmark.observe(state,side,t)
            h.update(view,env.configuration)
            prev=view['players']
            for player,a in zip(state,actions):
                player.action=a
            carbon.compute_next_board(state,env)
            board=state[0].observation
            pl=board.players
            assert cash==[p[0] for p in pl]
            for i in (0,1):
                old=prev[i][2]
                new=pl[i][2]
                row=counts[side^i]
                row['tree_absorb']+=sum(board.trees[k][1] for k in pl[i][3])
                row['collector_turns']+=sum(w[2]=='COLLECTOR' for w in old.values())
                row['tree_turns']+=len(pl[i][3])
                for uid,(q,c,kind) in old.items():
                    if uid in new:
                        if kind=='COLLECTOR' and c>0 and new[uid][0] in pl[i][1].values():
                            row['delivered_previous_load']+=c
                        continue
                    if c<=0:
                        continue
                    row['loaded_losses']+=1
                    row['lost_cargo']+=c
                    if side!=i:
                        continue
                    # Rebuild candidate actions using only that turn's masked history.
                    n,m,p=schedule['candidate']['budget']
                    plans,replies,prior,f=propose(net,h,view,env.configuration,n,m)
                    selected=choose(f,prior,weights,p)
                    assert commands(prev[i],plans[selected])==actions[i]
                    slot=list(old).index(uid)
                    destinations=DST[q,plans[:,slot]]
                    chosen=int(destinations[selected])
                    _,enemy_q,used,plant,load,_=describe(prev[1-i],replies)
                    predicted=int(np.count_nonzero(((enemy_q==chosen)&used&~plant&(load<=c)).any(axis=1)))
                    # Worst case over all legal single-worker moves, including a possible hire.
                    danger=set()
                    enemy=prev[1-i]
                    for pos,v,role in enemy[2].values():
                        if role=='COLLECTOR' and v<=c:
                            danger.update(DST[pos])
                    if enemy[0]>=30 and len(enemy[2])<10:
                        danger.update(enemy[1].values())
                    secure=set(DST[q])-danger-set(enemy[1].values())
                    safe_plans=[j for j,v in enumerate(destinations) if v in secure]
                    if safe_plans:
                        category='safe_in_pool'
                    elif secure:
                        category='safe_not_proposed'
                    else:
                        category='no_safe_cell'
                    events.append(dict(seed=seed,seat=side,step=t,cargo=round(c,4),cell=q,
                        chosen=chosen,greedy=int(destinations[0]),safe_cells=sorted(map(int,secure)),
                        safe_plans=len(safe_plans),predicted_kill=predicted,category=category))
        results.append(dict(seed=seed,seat=side,teams=[dict(r) for r in counts]))
    totals=[sum((Counter(g['teams'][i]) for g in results),Counter()) for i in (0,1)]
    averages=[{k:round(v/len(results),2) for k,v in d.items()} for d in totals]
    groups={}
    for name,condition in [
        ('safe_in_pool',lambda e:e['category']=='safe_in_pool'),
        ('safe_not_proposed',lambda e:e['category']=='safe_not_proposed'),
        ('no_safe_cell',lambda e:e['category']=='no_safe_cell'),
        ('not_predicted',lambda e:e['predicted_kill']==0),
        ('greedy_safe',lambda e:e['greedy'] in e['safe_cells'])]:
        selected=[e for e in events if condition(e)]
        groups[name]=dict(n=len(selected),cargo=round(sum(e['cargo'] for e in selected),2))
    report=dict(team_means=averages,groups=groups,matches=results,losses=events)
    (folder/'diagnosis.json').write_text(json.dumps(report,indent=2)+'\n')
    print(averages)
    print(groups)


if __name__=='__main__':
    analyze(Path(sys.argv[1]), Path(sys.argv[-1]))

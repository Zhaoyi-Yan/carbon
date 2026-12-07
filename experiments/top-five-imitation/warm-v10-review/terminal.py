"""Carry each game's first eligible matched substitution to the referee result twice."""
import gzip
import json
import numpy as np

from forks import HERE, load_strategy, new_game, encoder, observe, heads, archive_state, restore, rollout, advance


def main():
    probe=json.loads((HERE/'forks.json').read_text())
    m=load_strategy('terminal_hunt',HERE/'submission.py')
    output=[]
    for group,path in [('eight','warm-v10/screen-0.jsonl.gz'),('earlier','vs-v10/standard.jsonl.gz')]:
        with gzip.open(HERE.parent/path) as stream:
            for line in stream:
                game=json.loads(line)
                side=next(s for s,pl in enumerate(game['players']) if pl['sha256'].startswith('11bd5b59'))
                ticks=[c['t'] for c in probe['cases'] if c['seed']==game['seed'] and c['side']==side and c['panel']==group]
                if not ticks:continue
                tick=min(ticks);state,env=new_game(game['seed'],300);cfg=dict(env.configuration)
                trackers=[m.BeliefTracker(m._Bel,s) for s in (0,1)];old=None
                for t,(acts,cash) in enumerate(game['actions_and_post_cash']):
                    ps=state[0].observation.players
                    observations=[observe(state,s,t) for s in (0,1)]
                    x=[encoder(m,observations[s],cfg,trackers[s],old,t==tick and s==side) for s in (0,1)]
                    if t==tick:
                        units=m._hunter_context(ps[side],ps[1-side])
                        hints=heads(m,x[side],units)
                        alt=list(acts);alt[side]=m._hunter_offer(observations[side],acts[side],{},hints,old)
                        assert alt[side] is not None
                        snap=archive_state(state)
                        for salt in (0,23981):
                            scores=[rollout(m,snap,cfg,old,trackers,order,side,t,game['seed']+salt,terminal=True)['final']
                                    for order in (acts,alt)]
                            output.append(dict(panel=group,seed=game['seed'],seat=side,t=t,salt=salt,
                                               base=round(scores[0],2),alternative=round(scores[1],2),
                                               delta=round(scores[1]-scores[0],2)))
                        break
                    for s in (0,1):trackers[s].set_actions(ps,acts[s])
                    advance(state,env,acts);old=ps
                    assert all(abs(p[0]-c)<.005 for p,c in zip(state[0].observation.players,cash))
    summary={}
    for group in ('eight','earlier'):
        rows=[r for r in output if r['panel']==group]
        summary[group]=dict(pairs=len(rows),unique_positions=len(rows)//2,
            mean_delta=round(float(np.mean([r['delta'] for r in rows])),2),
            base_wins=sum(r['base']>0 for r in rows),alternative_wins=sum(r['alternative']>0 for r in rows),
            gained=sum(r['base']<=0<r['alternative'] for r in rows),lost=sum(r['alternative']<=0<r['base'] for r in rows))
    (HERE/'terminal.json').write_text(json.dumps(dict(summary=summary,branches=output),indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    main()

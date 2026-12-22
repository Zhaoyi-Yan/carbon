"""Recheck the only early finish and its reverse-seat partner, using saved actions."""
from features7 import HERE, benchmark, read
from zerosum_env.envs.carbon import carbon
import gzip
import json


def audit(game):
    st,env=benchmark.new_game(game['seed'],300)
    seat=next(i for i,p in enumerate(game['players']) if p['name']=='X7')
    points={}
    for step,(orders,cash) in enumerate(game['actions_and_post_cash'],1):
        for i in range(2):
            st[i].action=orders[i]
        carbon.compute_next_board(st,env)
        public=st[0].observation.players
        assert [p[0] for p in public]==cash
        if step in (100,game['turns']):
            amount,_,workers,trees=public[seat]
            points[str(step)]=dict(cash=amount,workers=len(workers),trees=len(trees),
                                   rival_cash=public[1-seat][0])
    if step<299:
        assert all(p.status=='DONE' for p in st)
        assert not workers and not trees and amount<env.configuration.recCollectorCost
    return dict(seed=game['seed'],seat=seat,turns=step,states=points)


if __name__=='__main__':
    data=HERE/'evidence'
    with gzip.open(data/'holdout.jsonl.gz') as stream:
        logs=[json.loads(line) for line in stream]
    seeds={g['seed'] for g in logs if g['turns']<299}
    result=[audit(g) for g in logs if g['seed'] in seeds]
    path=data/'early.json'
    if path.exists():
        assert read(path)==result
    else:
        path.write_text(json.dumps(result,indent=2)+'\n')
    print(result)

"""First 50 turns of each match. Track first capture of every newly planted tree."""
import gzip
import json
import statistics as stats
from pathlib import Path
import sys
from environment import benchmark
from core import DIST,STEP
from protocol import G4
from zerosum_env.envs.carbon import carbon


def trace(game):
    st,env=benchmark.new_game(game['seed'],300)
    seat=int(game['players'][0]['sha256']==G4)
    trees={}
    for t,(cmd,cash) in enumerate(game['actions_and_post_cash'][:50],1):
        old=st[0].observation.players
        for s in (0,1):
            st[s].action=cmd[s]
        carbon.compute_next_board(st,env)
        new=st[0].observation
        assert [team[0] for team in new.players]==cash
        for i in (0,1):
            for uid,(pos,age) in new.players[i][3].items():
                if uid not in trees:
                    def closest(side,role):
                        return int(min([DIST[pos,q] for q,c,k in old[side][2].values() if k==role]+[16]))
                    def depot(side):
                        return int(min(DIST[pos,q] for q in old[side][1].values()))
                    trees[uid]=dict(side=i^seat,turn=t,cell=pos,home=depot(i),away=depot(1-i),
                        planter=closest(1-i,'PLANTER'),guard=closest(i,'COLLECTOR'),
                        hunter=closest(1-i,'COLLECTOR'),neighbors=round(sum(new.full_carbon[z] for z in STEP[pos,1:]),2),
                        until_loss=None,gross_before_loss=0.)
                r=trees[uid]
                if r['until_loss'] is None:
                    if r['side']!=i^seat:
                        r['until_loss']=t-r['turn']
                    else:
                        r['gross_before_loss']+=new.trees[uid][1]
    return dict(seed=game['seed'],seat=seat,turns=min(game['turns'],50),trees=list(trees.values()))


def summarize(rows):
    summary=[]
    for s in range(2):
        trees=[r for g in rows for r in g['trees'] if r['side']==s]
        # Avoid right censoring when estimating 10-turn risks.
        early=[r for g in rows for r in g['trees'] if r['side']==s and r['turn']+10<=g['turns']]
        lost=[r['until_loss'] for r in trees if r['until_loss'] is not None]
        def risk(group):
            return [sum((r['until_loss'] or 99)<=10 for r in group),len(group)]
        summary.append(dict(planted=len(trees),lost_by_50=len(lost),loss_median=stats.median(lost) if lost else None,
            average_neighbors=round(stats.mean(r['neighbors'] for r in trees),2) if trees else None,
            within10=risk(early),near_guard=risk([r for r in early if r['guard']<=3]),
            far_guard=risk([r for r in early if r['guard']>3])))
    return summary


if __name__=='__main__':
    folder=Path(sys.argv[1])
    rows=[trace(json.loads(b)) for b in gzip.open(folder/'actions.jsonl.gz')]
    assert len(rows)==40
    report=dict(summary=summarize(rows),games=rows)
    data=json.dumps(report,indent=2)+'\n'
    if '--verify' in sys.argv:
        assert (folder/'retention.json').read_text()==data
    else:
        (folder/'retention.json').write_text(data)
    print(report['summary'])

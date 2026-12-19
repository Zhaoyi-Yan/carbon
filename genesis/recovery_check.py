"""Measure preventable stalls under a fixed definition on the archived trajectories."""
import gzip
import json
from pathlib import Path
import sys
from build import HERE
from recover import recover
sys.path.insert(0,str(HERE.parent))
import benchmark
benchmark.configure_engine()
from zerosum_env.envs.carbon import carbon


def check(folder):
    rows=[]
    for line in gzip.open(folder/'actions.jsonl.gz'):
        game=json.loads(line)
        side=int(game['players'][1]['name'].startswith('Genesis'))
        state,env=benchmark.new_game(game['seed'],300)
        missed=[]
        idle=0
        for t,(actions,cash) in enumerate(game['actions_and_post_cash']):
            obs=benchmark.observe(state,side,t)
            p=obs['players'][side]
            if not p[2] and p[0]>=30:
                idle+=1
            fixed=recover(obs,env.configuration,actions[side])
            if fixed!=actions[side]:
                missed.append(t)
            for player,cmd in zip(state,actions):
                player.action=cmd
            carbon.compute_next_board(state,env)
            assert cash==[team[0] for team in state[0].observation.players]
        rows.append(dict(seed=game['seed'],seat=side,zero_workers_with_funds=idle,
                         missed_turns=missed,cash=game['cash'][side],reward=game['scores'][side]))
    return sorted(rows,key=lambda x:(x['seed'],x['seat']))


if __name__=='__main__':
    path=Path(sys.argv[1])
    report={variant:check(path/variant) for variant in ('escape','recovery')}
    for variant,rows in report.items():
        print(variant,[(r['seed'],r['seat'],len(r['missed_turns']),r['cash']) for r in rows])
    assert not any(r['missed_turns'] for r in report['recovery'])
    (path/'recovery'/'audit.json').write_text(json.dumps(report,indent=2)+'\n')

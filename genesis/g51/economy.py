"""Post-batch economics at matched horizons. Opening covers all 40 games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import statistics
from pathlib import Path
import sys
from protocol import G4
from environment import benchmark
from core import STEP, MOVES, np
from zerosum_env.envs.carbon import carbon


def measure(g):
    st,env=benchmark.new_game(g['seed'],300)
    seat=int(g['players'][0]['sha256']==G4)
    totals=[Counter(),Counter()]
    records={}
    for t,(commands,cash) in enumerate(g['actions_and_post_cash'],1):
        previous=st[0].observation.players
        price=20+5*1.235**sum(a<50 for p in previous for q,a in p[3].values())
        for s in (0,1):
            st[s].action=commands[s]
        carbon.compute_next_board(st,env)
        ob=st[0].observation
        assert cash==[p[0] for p in ob.players]
        for s,p in enumerate(ob.players):
            old=previous[s]
            rival=previous[1-s]
            row=totals[s]
            row['owned']=len(p[3])
            row['workers']=len(p[2])
            for uid,(cell,age) in p[3].items():
                row['gross']+=ob.trees[uid][1]
                if uid not in old[3]:
                    if uid in rival[3]:
                        row['captures']+=1
                        row['seize_paid']+=20
                    else:
                        row['planted']+=1
                        row['plant_paid']+=price if old[3] else 20
            funds=old[0]
            count=len(old[2])
            for uid in old[1]:
                if uid in commands[s] and funds>=30 and count<10:
                    row['hire_planter' if commands[s][uid]=='RECPLANTER' else 'hire_collector']+=1
                    funds-=30
                    count+=1
            hunters=[q for q,w,r in rival[2].values() if r=='COLLECTOR']
            for uid,(q,load,kind) in old[2].items():
                if kind!='PLANTER':
                    continue
                row['planter_turns']+=1
                dest=int(STEP[q,MOVES.index(commands[s].get(uid,''))])
                risky=any(h in STEP[dest] for h in hunters)
                row['exposed']+=int(risky)
                if uid not in p[2]:
                    row['lost_planters']+=1
                    row['no_clear_exit']+=int(all(any(h in STEP[a] for h in hunters) for a in STEP[q]))
        if t in (25,50,100,299):
            records[t]=[dict(totals[seat]),dict(totals[1-seat])]
    return dict(seed=g['seed'],seat=seat,metrics=records)


def analyze(folder):
    games=[json.loads(b) for b in gzip.open(folder/'actions.jsonl.gz')]
    assert len(games)==40
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(measure,games))
    paired={(g['seed'],g['seat']) for g in json.load(open(folder/'results.json'))['rows'] if g['counted']}
    report={}
    for t in (25,50,100,299):
        subset=[g['metrics'][t] for g in rows if t in g['metrics'] and (t<=50 or (g['seed'],g['seat']) in paired)]
        keys=sorted({k for pair in subset for side in pair for k in side})
        report[t]=dict(n=len(subset),means={k:[round(statistics.mean(pair[s].get(k,0) for pair in subset),3)
                                            for s in (0,1)] for k in keys})
    output=json.dumps(dict(summary=report,games=rows),indent=2)+'\n'
    if '--verify' in sys.argv:
        assert (folder/'economy.json').read_text()==output
    else:
        (folder/'economy.json').write_text(output)
    for t in (25,50,299):
        print(t,report[t])


if __name__=='__main__':
    analyze(Path(sys.argv[1]))

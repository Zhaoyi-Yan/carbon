"""Verify the complete predefined batch before emitting any statistics."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from statistics import mean, median

import numpy as np
from dataset import HERE, ORBIT
from review import dump
# The import path for the original arena verifier has a hyphenated folder.
sys.path.insert(0, str(HERE.parent / 'carbon-rebuild'))
from evaluate import report

V2='9a73969d7a9abe8f7484a7c923c5decd510f5d5b3acffe30a1ac784ed64c96b5'


def calculate(path):
    data=path.read_bytes()
    if path.suffix == '.gz':
        data=gzip.decompress(data)
    schedule=json.loads((HERE/'schedule.json').read_text())
    assert len(schedule)==20 and len(data.splitlines())==40
    layouts={m['seed']:m['layout'] for m in schedule}
    records=[json.loads(line) for line in data.splitlines()]
    assert all(g['layout_sha256']==layouts[g['seed']] for g in records)
    assert all(g['engine_sha256']==records[0]['engine_sha256'] for g in records)
    # Checks hashes, seat completeness and layout. Replays all complete
    # matches from actions in the bundled engine, comparing every cash entry.
    res=report(data,V2,ORBIT,list(layouts))
    res['engine_sha256']=records[0]['engine_sha256']
    rows=res['rows']
    ok=[r for r in rows if r['counted']]
    pair={s:[next(r for r in rows if r['seed']==s and r['seat']==i) for i in [0,1]] for s in layouts}
    pairs=[[a['margin'],b['margin']] for a,b in pair.values() if a['counted'] and b['counted']]
    summary=res['summary']
    if pairs:
        m=np.array(pairs)
        rng=np.random.default_rng(1093)
        draws=rng.integers(len(m),size=(50000,len(m)))
        intervals={}
        for key,stat in [('margin',m.mean(1)),('win_rate',(m>0).mean(1))]:
            estimates=stat[draws].mean(1)
            intervals[key]=[round(float(x),4) for x in np.quantile(estimates,[.025,.975])]
        summary.update(bootstrap_95=intervals, median=round(median(r['margin'] for r in ok),2),
                       double_win=int(np.all(m>0,axis=1).sum()),double_loss=int(np.all(m<0,axis=1).sum()),
                       by_seat=[dict(wins=int((s>0).sum()),draws=int((s==0).sum()),losses=int((s<0).sum()),
                                     margin=round(float(s.mean()),2)) for s in m.T],
                       mean_by_turn={t:round(mean(r['cash_margins'][t] for r in ok),2)
                                     for t in (50,100,150,190,250,299)})
    res['timings']={}
    for sha,name in ((V2,'V2'),(ORBIT,'Orbit')):
        ps=[p for r in rows for p in r['players'] if p['sha256']==sha]
        res['timings'][name]=dict(mean_step=round(sum(p['total_act_seconds'] for p in ps)/max(1,sum(p['calls'] for p in ps)),4),
                                 max_step=round(max(p['max_act_seconds'] for p in ps),4),
                                 slow_steps=sum(p['slow_steps'] for p in ps),
                                 faults=sum(bool(p['failure']) for p in ps))
    res['log_sha256']=sha256(data).hexdigest()
    dump('results.json',res)
    if path.suffix!='.gz':
        (HERE/'actions.jsonl.gz').write_bytes(gzip.compress(data,mtime=0))
    print(summary,res['timings'])
    for s,(a,b) in pair.items():
        print(s,a.get('margin',a['status']),b.get('margin',b['status']))
    lines=['# 逐图成绩','', '正分差表示 Orbit-V2 领先。原始行动、双方资金及异常见 [actions.jsonl.gz](actions.jsonl.gz)。',
           '', '|地图种子|V2 坐 0 号位|V2 坐 1 号位|地图平均分差|', '|---:|---:|---:|---:|']
    for s,(a,b) in pair.items():
        def cell(r):
            return f"{r['margin']:+.2f}" if 'margin' in r else f"{r['status']} ({r['turns']} 步)"
        paired=f"{(a['margin']+b['margin'])/2:+.2f}" if a['counted'] else '排除'
        lines.append(f"|{s}|{cell(a)}|{cell(b)}|{paired}|")
    (HERE/'games.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    calculate(Path(sys.argv[1]))

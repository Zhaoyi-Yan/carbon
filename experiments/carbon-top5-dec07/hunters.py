"""Measure offensive opportunities per opponent carrying at least 100 carbon."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
from tactics import _CT_DIST,_CT_STEP,_CT_ACTIONS
p=argparse.ArgumentParser()
p.add_argument('index',type=Path)
p.add_argument('archive',type=Path)
a=p.parse_args()
labels={'0f9896ed3dc3cd7bfad29fe2dd38d6fb':'v9','03d6bbec62009e6a3ad78b36502b42df':'RyanX-V6',
        '5e24d4049654afd1ece9726ed7044d36':'Athena','533460bb6a830a77d5f178a8be1b8837':'Moirai'}
all_stats=defaultdict(list)
for row in json.loads(a.index.read_text()):
    ids=[labels.get(row['strategies'][ab]['id']) for ab in row['order']]
    if not any(ids):continue
    with gzip.open(a.archive/row['file']) as st:frames=json.load(st)['steps']
    stats=[Counter(),Counter()]
    for before,after in zip(frames,frames[1:]):
        players=before[0]['observation']['players']
        acts=[f['action'] or {} for f in after]
        for side,name in enumerate(ids):
            if not name:continue
            c=stats[side]
            own,opp=players[side],players[1-side]
            op_h=list(opp[1].values())
            my_h=list(own[1].values())
            hunters=[(k,pos,load) for k,(pos,load,kind) in own[2].items() if kind=='COLLECTOR' and load<35]
            c['light_worker_turns']+=len(hunters)
            c['light_foe_half']+=sum(_CT_DIST[pos,op_h].min()<_CT_DIST[pos,my_h].min() for _,pos,_ in hunters)
            c['light_near_foe_base']+=sum(_CT_DIST[pos,op_h].min()<=3 for _,pos,_ in hunters)
            c['all_worker_turns']+=len(own[2])
            heads=[int(_CT_STEP[pos,_CT_ACTIONS.index(acts[side].get(k,'NONE'))]) for k,pos,_ in hunters]
            for uid,(pos,cargo,kind) in opp[2].items():
                if kind!='COLLECTOR' or cargo<100:continue
                c['carrier_turns']+=1
                ds=[_CT_DIST[pos,h] for _,h,_ in hunters]
                if not ds or min(ds)>2:continue
                c['in_reach_turns']+=1
                target=int(_CT_STEP[pos,_CT_ACTIONS.index(acts[1-side].get(uid,'NONE'))])
                feasible=sum(_CT_DIST[target,h]<=1 for _,h,_ in hunters)
                if feasible:
                    c['interceptible_turns']+=1
                if target in heads:
                    c['matched_landing']+=1
                    c['matched_amount']+=cargo
    for side,name in enumerate(ids):
        if name:all_stats[name].append({'id':row['id'],**{k:round(float(v),3) for k,v in stats[side].items()}})
dest=Path(__file__).resolve().parent/'results'/'hunter-opportunities.json'
dest.write_text(json.dumps(all_stats,indent=2)+'\n')
for label,rs in all_stats.items():
 c=Counter()
 for r in rs:c.update({k:v for k,v in r.items() if k!='id'})
 print(label,'low load/worker',round(c['light_worker_turns']/c['all_worker_turns'],2),
       'invade/low',round(c['light_foe_half']/max(1,c['light_worker_turns']),2),'toprey',
       round(c['in_reach_turns']/max(1,c['carrier_turns']),2),'possible/game',
       round(c['interceptible_turns']/len(rs),1),'contact/possible',
       round(c['matched_landing']/max(1,c['interceptible_turns']),2))

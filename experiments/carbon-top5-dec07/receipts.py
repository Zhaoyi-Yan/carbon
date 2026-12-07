"""Follow carriers after a large cargo gain to an official deposit or a removal."""
from collections import Counter, defaultdict
import argparse
import gzip
import json
from pathlib import Path
from tactics import _CT_STEP, _CT_ACTIONS

p = argparse.ArgumentParser()
p.add_argument('index',type=Path)
p.add_argument('archive',type=Path)
a=p.parse_args()
names={'0f9896ed3dc3cd7bfad29fe2dd38d6fb':'v9','03d6bbec62009e6a3ad78b36502b42df':'RyanX-V6',
       '5e24d4049654afd1ece9726ed7044d36':'Athena','533460bb6a830a77d5f178a8be1b8837':'Moirai'}
results=defaultdict(list)
for r in json.loads(a.index.read_text()):
    roles=[names.get(r['strategies'][label]['id']) for label in r['order']]
    if not any(roles): continue
    with gzip.open(a.archive/r['file']) as f:
        frames=json.load(f)['steps']
    for side,team in enumerate(roles):
        if not team:continue
        active={}
        events=Counter()
        for before,after in zip(frames,frames[1:]):
            own=before[0]['observation']['players'][side]
            now=after[0]['observation']['players'][side]
            acts=after[side]['action'] or {}
            step=after[0]['observation']['step']
            arriving=defaultdict(list)
            for k,(pos,cargo,_) in own[2].items():
                arriving[int(_CT_STEP[pos,_CT_ACTIONS.index(acts.get(k,'NONE'))])].append((k,cargo))
            for k,(initial,started) in list(active.items()):
                if k not in now[2]:
                    status='removed'
                elif now[2][k][1] < 1 and now[2][k][0] in now[1].values():
                    status='deposited'
                else:
                    continue
                events[status]+=1
                events[status+'_original_cargo']+=initial
                events[status+'_steps']+=step-started
                del active[k]
            for k,(pos,cargo,role) in now[2].items():
                if k in active or k not in own[2] or role!='COLLECTOR' or cargo<100:continue
                ally=sum(c for other,c in arriving[pos] if other!=k)
                if cargo-own[2][k][1]-ally>45:
                    active[k]=(cargo,step)
        events['unfinished']+=len(active)
        results[team].append({'id':r['id'],**{k:round(v,2) for k,v in events.items()}})
out=Path(__file__).resolve().parent/'results'/'large-receipts.json'
out.write_text(json.dumps(results,indent=2)+'\n')
for k,arr in results.items():
    sums=Counter()
    for r in arr:sums.update({c:v for c,v in r.items() if c!='id'})
    print(k,{f:round(sums[f],1) for f in ('deposited','removed','unfinished','deposited_original_cargo','removed_original_cargo')})

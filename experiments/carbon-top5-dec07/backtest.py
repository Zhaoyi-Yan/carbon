"""One-step replay counterfactual with fixed opponent replies and neutral root logits."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import gzip
import json
import numpy as np
import tactics as t

here = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument('index',type=Path)
p.add_argument('archive',type=Path)
a = p.parse_args()
for k,v in json.loads((here/'weights.json').read_text()).items():
    setattr(t, '_CT_'+k, np.asarray(v, np.float32))
test = {g['id'] for g in json.loads((here/'results/predictor.json').read_text())['games'] if g['split']=='test'}
v9 = '0f9896ed3dc3cd7bfad29fe2dd38d6fb'
teacher = '03d6bbec62009e6a3ad78b36502b42df'
zero = np.zeros((225,5))
def contest_value(players, side, actions, config):
    landings = defaultdict(list)
    for i,pl in enumerate(players):
        for key,(pos,cargo,role) in pl[2].items():
            direction = t._CT_ACTIONS.index(actions[i].get(key,'NONE'))
            landings[t._CT_STEP[pos,direction]].append((i,cargo,role))
        cash, room = pl[0], config['workerLimit']-len(pl[2])
        for key,pos in pl[1].items():
            op = actions[i].get(key)
            if op in ('RECCOLLECTOR','RECPLANTER'):
                cost = config['recCollectorCost'] if op=='RECCOLLECTOR' else config['recPlanterCost']
                if room>0 and cash>=cost:
                    landings[pos].append((i,0,'COLLECTOR' if op=='RECCOLLECTOR' else 'PLANTER'))
                    cash -= cost
                    room -= 1
    own_losses, enemy_losses = 0,0
    for group in landings.values():
        if len(group)==1 or len({i for i,_,_ in group})==1:
            continue
        carriers = [unit for unit in group if unit[2]=='COLLECTOR']
        if not carriers:
            continue
        lowest = min(cargo for i,cargo,role in carriers)
        winners = [i for i,cargo,role in carriers if cargo==lowest]
        if len(winners)!=1:
            continue
        for i,cargo,role in group:
            if i != winners[0]:
                if i == side: own_losses += cargo
                else: enemy_losses += cargo
    return np.array([own_losses,enemy_losses])
report = defaultdict(list)
for row in json.loads(a.index.read_text()):
    ids = [row['strategies'][ab]['id'] for ab in row['order']]
    if (row['id'] not in test and v9 not in ids) or set(row['statuses'].values())!={'DONE'}:
        continue
    with gzip.open(a.archive/row['file']) as f:
        g=json.load(f)
    side = ids.index(v9) if v9 in ids else 1-ids.index(teacher)
    group = 'v9_recent' if v9 in ids else 'other_vs_RyanX_V6_held'
    previous = None
    changed, original, revised = 0, np.zeros(2), np.zeros(2)
    for before, after in zip(g['steps'],g['steps'][1:]):
        obs = dict(before[0]['observation'],player=side)
        acts = [frame['action'] or {} for frame in after]
        alt = t._ct_tactics(obs,previous,dict(acts[side]),zero)
        previous = obs['players']
        if alt == acts[side]:
            continue
        changed += 1
        original += contest_value(previous,side,acts,g['configuration'])
        acts[side] = alt
        revised += contest_value(previous,side,acts,g['configuration'])
    report[group].append(dict(id=row['id'], changed_rounds=changed, before=original.round(2).tolist(),
                              after=revised.round(2).tolist(),gain=round(float((original-revised)@[1,-1]),2)))
(here/'results'/'replay-backtest.json').write_text(json.dumps(report,indent=2)+'\n')
for group,rs in report.items():
    print(group,len(rs),round(sum(r['gain'] for r in rs)/len(rs),1),sum(r['changed_rounds'] for r in rs))

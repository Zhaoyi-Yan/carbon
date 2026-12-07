"""Attribute carrier removals using both legal moves, recruitment and collision priority."""
from collections import Counter, defaultdict
import argparse
import gzip
import json
from pathlib import Path
from tactics import _CT_STEP, _CT_ACTIONS

parser = argparse.ArgumentParser()
parser.add_argument('index',type=Path)
parser.add_argument('archive',type=Path)
args = parser.parse_args()
target = {'0f9896ed3dc3cd7bfad29fe2dd38d6fb':'yan-QQ-v9',
          '03d6bbec62009e6a3ad78b36502b42df':'RyanX-V6',
          '5e24d4049654afd1ece9726ed7044d36':'Athena',
          '533460bb6a830a77d5f178a8be1b8837':'Moirai'}
out = defaultdict(Counter)
for row in json.loads(args.index.read_text()):
    names = [target.get(row['strategies'][ab]['id']) for ab in row['order']]
    if not any(names) or set(row['statuses'].values()) != {'DONE'}:
        continue
    with gzip.open(args.archive / row['file']) as stream:
        frames = json.load(stream)['steps']
    for team in filter(None,names):
        out[team]['games'] += 1
    for before, after in zip(frames,frames[1:]):
        obs = before[0]['observation']
        players = obs['players']
        following = after[0]['observation']['players']
        arrivals = defaultdict(list)
        planted = []
        for i, (_,bases,workers,trees) in enumerate(players):
            actions = after[i]['action'] or {}
            for k, (p,c,role) in workers.items():
                d = int(_CT_STEP[p, _CT_ACTIONS.index(actions.get(k,'NONE'))])
                arrivals[d].append((i,k,c,role))
            for k,p in bases.items():
                # A recruit may die immediately. Recover successful recruits at an
                # empty base from requested action plus referee affordability/order.
                action = actions.get(k)
                if action:
                    planted.append((i,p,action))
        for i in (0,1):
            cost = 30
            available = players[i][0]
            left = 10-len(players[i][2])
            for team,p,action in planted:
                if team == i and left > 0 and available >= cost:
                    role = {'RECCOLLECTOR':'COLLECTOR','RECPLANTER':'PLANTER'}.get(action)
                    if role:
                        arrivals[p].append((i,'newborn',0,role))
                        available -= cost
                        left -= 1
        for d, group in arrivals.items():
            collectors = [v for v in group if v[3]=='COLLECTOR']
            if not collectors:
                continue
            light = min(v[2] for v in collectors)
            winners = [v for v in collectors if v[2]==light]
            for side,k,cargo,role in collectors:
                name = names[side]
                if not name or cargo < 100 or k in following[side][2]:
                    continue
                if len(group)==1:
                    cause = 'other_removal'
                elif len(winners)==1:
                    cause = 'friendly_transfer' if winners[0][0]==side else 'enemy_capture'
                else:
                    cause = 'collision_tie'
                out[name][cause+'_events'] += 1
                out[name][cause+'_cargo'] += round(cargo,3)
        for side,name in enumerate(names):
            if name and obs['step'] in (50,100,150,200,250):
                out[name][f'trees_t{obs["step"]}'] += len(players[side][3])
output = {team:{k:round(v,3) for k,v in stats.items()} for team,stats in out.items()}
(Path(__file__).resolve().parent/'results'/'replay-collisions.json').write_text(json.dumps(output,indent=2)+'\n')
for name,stats in output.items():
    print(name,stats['games'],{k:round(stats.get(k,0)/stats['games'],1) for k in ('enemy_capture_cargo','friendly_transfer_cargo','collision_tie_cargo','trees_t250')})

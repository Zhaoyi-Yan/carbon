"""Observe same-home arrivals and contested pursuit under a fixed opportunity definition."""
import argparse,collections,concurrent.futures,gzip,json
from pathlib import Path
import numpy as np
from policy import LAND,DIST,ACTIONS

here=Path(__file__).resolve().parent
def study(task):
    row,group,cache=task
    with gzip.open(cache/row['file']) as f:steps=json.load(f)['steps']
    players=[frame[0]['observation']['players'] for frame in steps]
    ret=[]
    for sample in group:
        side=sample['seat'];foe=1-side
        stats=collections.Counter()
        events={}
        for t in range(299):
            pl,op=players[t][side],players[t][foe]
            next_pl=players[t+1][side]
            moves=[x['action'] or {} for x in steps[t+1]]
            enemy_heads=collections.defaultdict(list)
            for key,(pos,cargo,role) in op[2].items():
                if role=='COLLECTOR' and cargo>=100:
                    target=int(LAND[pos,ACTIONS.index(moves[foe].get(key,'NONE'))])
                    enemy_heads[target].append(key)
            home=set(pl[1].values());arrivals=collections.defaultdict(list)
            for key,(pos,cargo,role) in pl[2].items():
                if role!='COLLECTOR':continue
                end=int(LAND[pos,ACTIONS.index(moves[side].get(key,'NONE'))])
                arrivals[end].append((key,cargo))
                if cargo<35 and key in next_pl[2] and end in enemy_heads:
                    events.setdefault(t,set()).update((key,k) for k in enemy_heads[end])
            for dest,units in arrivals.items():
                if len(units)<2 or not any(v>0 for k,v in units):continue
                k='base' if dest in home else 'away'
                stats[k+'_merges']+=1
                if t>=279:stats[k+'_last20']+=1
        for t in range(0,292,3):
            pl,op=players[t][side],players[t][foe]
            homes=list(op[1].values())
            rich=[(k,q,load) for k,(q,load,role) in op[2].items() if role=='COLLECTOR' and load>=100]
            if not rich:continue
            home_dist=DIST[:,homes].min(1)
            for uid,(p,load,role) in pl[2].items():
                if role!='COLLECTOR' or load>=35:continue
                pool=[(v/(1+DIST[p,q]),k,q) for k,q,v in rich if 3<=DIST[p,q]<=6 and home_dist[q]>=2]
                if not pool:continue
                _,enemy,q=max(pool)
                # Identify the corridor on the original board, before either player's next move.
                lane=(DIST[q]+home_dist==home_dist[q])&(home_dist>0)&(DIST[q]>=1)&(DIST[q]<=4)
                squares=np.flatnonzero(lane)
                if not len(squares):continue
                initial=DIST[p,squares].min()
                if initial<2:continue
                next_unit=players[t+2][side][2].get(uid)
                if not next_unit or enemy not in players[t+2][foe][2]:continue
                prefix='approach' if initial-DIST[next_unit[0],squares].min()>=2 else 'other'
                later=any((uid,enemy) in events.get(j,set()) for j in range(t+2,min(t+7,299)))
                stats[prefix+'_windows']+=1
                stats[prefix+'_hits']+=int(later)
        ret.append({'id':row['id'],'style':sample['style'],'seat':side,**{k:int(v) for k,v in stats.items()}})
    return ret

def main():
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);a=p.parse_args()
    src=json.loads((here/'sources.json').read_text())
    split=json.loads((here/'splits.json').read_text())
    index=collections.defaultdict(list)
    for r in split:
        if r['fold']=='train':index[r['id'],r['game']].append(r)
    jobs=[(r,index[r['id'],r['game']],a.cache) for r in src['games'] if (r['id'],r['game']) in index]
    with concurrent.futures.ProcessPoolExecutor(2) as pool:out=[r for chunk in pool.map(study,jobs,chunksize=3) for r in chunk]
    (here/'mechanisms.json').write_text(json.dumps(out,indent=1)+'\n')
    for st,tr in enumerate(src['teachers']):
        selected=[r for r in out if r['style']==st];c=collections.Counter()
        for r in selected:c.update({k:v for k,v in r.items() if k not in ('id','style','seat')})
        print(tr['name'],len(selected),{k:c[k] for k in ('base_merges','base_last20','approach_hits','approach_windows','other_hits','other_windows')})
if __name__=='__main__':main()

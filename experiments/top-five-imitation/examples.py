"""Extract two directly inspectable plays from held-out head-to-head matches."""
import argparse,json,gzip
from pathlib import Path
from policy import ACTIONS,LAND,DIST
here=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('cache',type=Path);a=p.parse_args()
m=json.loads((here/'sources.json').read_text());rs=json.loads((here/'splits.json').read_text())
games={(r['id'],r['game']):r for r in m['games']}
top={s['id'] for s in m['teachers']};result={}
for r in rs:
    if r['fold']!='test' or r['style'] not in (0,4):continue
    g=games[r['id'],r['game']]
    if not all(s['id'] in top for s in g['seats']):continue
    with gzip.open(a.cache/g['file']) as f:frames=json.load(f)['steps']
    side=r['seat']
    for j,(before,after) in enumerate(zip(frames,frames[1:])):
        players=before[0]['observation']['players']
        own,opp=players[side],players[1-side]
        acts=[v['action'] or {} for v in after]
        next_own=after[0]['observation']['players'][side]
        if r['style']==0 and j>=279 and 'joint' not in result:
            for home in own[1].values():
                workers=[{'id':k,'from':q,'load':v,'action':acts[side].get(k,'NONE')}
                         for k,(q,v,kind) in own[2].items() if kind=='COLLECTOR' and v>10 and
                         LAND[q,ACTIONS.index(acts[side].get(k,'NONE'))]==home]
                survivors=[k for k,(pos,v,role) in next_own[2].items() if pos==home and role=='COLLECTOR']
                if len(workers)>=2 and survivors:
                    result['joint']=dict(game=r['id'],game_number=r['game'],opponent=g['seats'][1-side]['name'],seed=r['seed'],seat=side,
                                         from_step=j,to_step=j+1,home=home,workers=workers,survivor=survivors[0])
                    break
        if r['style']==4 and j>=3 and 'intercept' not in result:
            for enemy,(q,c,role) in opp[2].items():
                if role!='COLLECTOR' or c<150:continue
                target=int(LAND[q,ACTIONS.index(acts[1-side].get(enemy,'NONE'))])
                for uid,(pos,load,kind) in own[2].items():
                    if load>30 or kind!='COLLECTOR' or uid not in next_own[2] or next_own[2][uid][0]!=target or next_own[2][uid][1]<c*.7:continue
                    hist=[fr[0]['observation']['players'] for fr in frames[j-3:j+1]]
                    if any(uid not in pl[side][2] or enemy not in pl[1-side][2] for pl in hist):continue
                    ps=[pl[side][2][uid][0] for pl in hist]
                    es=[pl[1-side][2][enemy][0] for pl in hist]
                    if DIST[ps[0],es[0]]<3:continue
                    result['intercept']=dict(game=r['id'],game_number=r['game'],opponent=g['seats'][1-side]['name'],seed=r['seed'],
                          seat=side,from_step=j,to_step=j+1,hunter_positions=ps,prey_positions=es,landing=target,
                          hunter_load=load,prey_load=c,surviving_load=next_own[2][uid][1])
                    break
                if 'intercept' in result:break
    if len(result)==2:break
(here/'examples.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))

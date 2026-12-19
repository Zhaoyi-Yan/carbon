"""Summarise loaded collectors, nearby guards and potential blockers in public games."""
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
V2_SHA = '9a73969d7a9abe8f7484a7c923c5decd510f5d5b3acffe30a1ac784ed64c96b5'
OURS = {'4205ffed8606a7df111a440a2d2f6f3e','41af69c5064391cee9237396ad95ef93'}
SOURCES = ['../v2/replays','../official-snapshot']


def save(name,obj):
    (HERE/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')


def wrapped(a,b):
    return min(abs(a-b),15-abs(a-b))


DIST = [[wrapped(a//15,b//15)+wrapped(a%15,b%15) for b in range(225)] for a in range(225)]
NB = [[(p-15)%225,p//15*15+(p+1)%15,(p+15)%225,p//15*15+(p-1)%15] for p in range(225)]


def layout(obs):
    key=[15,obs['full_carbon'],[sorted(p[1].values()) for p in obs['players']]]
    return sha256(json.dumps(key,separators=(',',':')).encode()).hexdigest()


def observed(frames):
    result=[Counter(),Counter()]
    for t in range(299):
        now,after=(frames[n][0]['observation']['players'] for n in (t,t+1))
        empty=[[w[0] for w in p[2].values() if w[2]=='COLLECTOR' and w[1]==0] for p in now]
        for i in (0,1):
            s=result[i]
            homes=now[i][1].values()
            receipt=frames[t+1][0]['observation']['trees']
            s['absorption']+=sum(receipt[tid][1] for tid in after[i][3] if tid in receipt)
            for wid,(p,c,k) in now[i][2].items():
                if k!='COLLECTOR':
                    continue
                dest=after[i][2].get(wid)
                if dest is None:
                    s['lost']+=c
                if c<100:
                    continue
                dh=min(DIST[p][b] for b in homes)
                paths=[q for q in NB[p] if min(DIST[q][b] for b in homes)<dh]
                foes=[q for q in empty[1-i] if DIST[p][q]<=3]
                friends=[q for q in empty[i] if DIST[p][q]<=2]
                s['turns']+=1
                s['heavy_loss']+=int(dest is None)
                if dest and dest[0] in homes:
                    s['arrivals']+=1
                    s['load_arrived']+=c
                if foes:
                    s['pressed']+=1
                    s['guard']+=bool(friends)
                    s['closed']+=bool(paths) and all(any(DIST[q][b]<=1 for b in foes) for q in paths)
                    s['detour']+=int(dest is not None and dest[0] not in paths)
                    s['dead_under_pressure']+=int(dest is None)
                if len(foes)>=2:
                    s['multiple']+=1
                if t>=150 and t<250:
                    s['mid_loss']+=int(dest is None)*c
    return result


def stats(data):
    s=sum(data,Counter())
    def per(a,b):
        return round(s[a]/max(1,s[b]),4)
    return dict(games=len(data),lost_per_game=round(s['lost']/len(data),1),
                arrivals_per_game=round(s['arrivals']/len(data),2),
                mean_arrival_load=per('load_arrived','arrivals'),
                heavy_loss_per_1000=round(1000*s['heavy_loss']/max(1,s['turns']),2),
                exposed=per('pressed','turns'),guarded_if_exposed=per('guard','pressed'),
                all_short_steps_covered=per('closed','pressed'),multi_enemy=per('multiple','pressed'))


def panel(folder):
    b=json.loads((folder/'board.json').read_text())
    top=sorted([s for s in b['strategies']+b['extra'] if s['board']=='heavy' and s['board_rank']<=20],
               key=lambda s:s['board_rank'])
    ranks={s['id']:s['board_rank'] for s in top}
    manifest=[]
    per_match=[]
    groups=defaultdict(list)
    seen=set()
    components={}
    hashes=[]
    for source,src in enumerate(SOURCES):
        root=folder/src
        hashes.append(subprocess.check_output(['git','-C',root,'rev-parse','HEAD'],text=True).strip())
        for g in json.loads((root/'index.json').read_text()):
            key=g['id'],g['game']
            if key in seen or g['steps']!=299 or set(g['statuses'].values())!={'DONE'}:
                continue
            seen.add(key)
            raw=(root/g['file']).read_bytes()
            frames=json.loads(gzip.decompress(raw))['steps']
            assert len(frames)==300
            sha=layout(frames[0][0]['observation'])
            ids=[g['strategies'][s]['id'] for s in g['order']]
            rk=[ranks.get(s,0) for s in ids]
            manifest.append(dict(id=g['id'],game=g['game'],src=source,file=g['file'],ranks=rk,layout=sha,
                                 sha256=sha256(raw).hexdigest(),ours=bool(set(ids)&OURS)))
            keys=components.get(sha,{sha}) | components.get(g['id'],{g['id']})
            for k in keys:
                components[k]=keys
            if not any(rk):
                continue
            scores=observed(frames)
            for i,r in enumerate(rk):
                if not r:
                    continue
                won=g['winner']==g['order'][i]
                group=top[r-1]['name'] if r<=2 else 'other_top20'
                groups[group].append(scores[i])
                groups[group+'/opponents'].append(scores[1-i])
                if r<=2:
                    rival=g['strategies'][g['order'][1-i]]['name']
                    per_match.append(dict(id=g['id'],game=g['game'],seat=i,rank=r,opponent=rival,
                                          win=won,margin=round(g['scores'][g['order'][i]]-g['scores'][g['order'][1-i]],2),
                                          own=dict(scores[i]),rival=dict(scores[1-i])))
                    if rk[1-i] in (1,2):
                        groups[group+'/direct'].append(scores[i])
    # Connected-component split also isolates previous Orbit evaluation layouts.
    ours={m['id'] for m in manifest if m['ours']}
    for m in manifest:
        comp=components[m['layout']]
        fold=int(min(k for k in comp if len(k)==64)[:8],16)%8
        m['split']='orbit' if comp & ours else {0:'valid',1:'test'}.get(fold,'train')
    data={k:stats(v) for k,v in groups.items()}
    print(data)
    print(Counter(m['split'] for m in manifest),Counter([m['opponent'] for m in per_match if m['rank']==2]))
    save('manifest.json',manifest)
    save('leader-games.json',per_match)
    save('study.json',dict(sources=hashes,top=[{k:s[k] for k in ('id','name','board_rank','rating','games','wins')}
                                              for s in top],summary=data))

if __name__=='__main__':
    panel(Path(sys.argv[1]))

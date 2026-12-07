"""Extract only the recorded expert's legal pre-move observation and next action."""
import argparse, collections, concurrent.futures, gzip, hashlib, json
from pathlib import Path
import numpy as np
from policy import ACTIONS,RECRUIT,DIST,LAND,encode,fresh,rules

here=Path(__file__).resolve().parent

def layout_id(initial):
    carbon=np.asarray(initial['full_carbon'],dtype='<f4').reshape(15,15)
    homes=[list(pl[1].values()) for pl in initial['players']]
    values=[]
    for flip in (0,1):
        for turns in range(4):
            grid=np.arange(225).reshape(15,15)
            grid=np.rot90(np.fliplr(grid) if flip else grid,turns)
            m=np.argsort(grid.ravel())
            for side in (0,1):
                a,b=[m[homes[s]] for s in (side,1-side)]
                for anchor in a:
                    y,x=divmod(int(anchor),15)
                    def coords(ps):
                        return bytes(sorted((((int(p)//15-y)%15)*15+(int(p)%15-x)%15) for p in ps))
                    values.append(coords(a)+coords(b)+np.roll(carbon.ravel()[grid],(-y,-x),axis=(0,1)).tobytes())
    return hashlib.sha256(min(values)).hexdigest()

def game(task):
    r,teachers,cache=task
    file=cache/r['file']
    raw=file.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==r['sha256']
    g=json.loads(gzip.decompress(raw))
    frames=g['steps']
    assert len(frames)==300
    cfg=g['configuration']
    layout=layout_id(frames[0][0]['observation'])
    out=[]
    for seat,strategy in enumerate(r['seats']):
        if strategy['id'] not in teachers:continue
        style=teachers.index(strategy['id'])
        mem=fresh()
        X,Y,D,H=[],[],[],[]
        count=collections.Counter()
        opponent=1-seat
        for before,after in zip(frames,frames[1:]):
            shared=before[0]['observation']
            obs={'players':shared['players'],'step':shared['step'],'player':seat,
                 'carbon':before[seat]['observation']['carbon']}
            own,opp=obs['players'][seat],obs['players'][opponent]
            old=mem['previous']
            X.append(encode(obs,cfg,mem))
            deadline,ambush=rules(obs,cfg,old)
            y=np.full((3,225),-1,np.int8)
            d,a=np.zeros(225,np.uint8),np.zeros(225,np.uint8)
            acts=after[seat]['action'] or {}
            opp_acts=after[opponent]['action'] or {}
            homes=list(own[1].values());foe_homes=list(opp[1].values())
            enemy_heads={}
            for key,(q,load,role) in opp[2].items():
                if role=='COLLECTOR' and load>=100:
                    p=int(LAND[q,ACTIONS.index(opp_acts.get(key,'NONE'))])
                    enemy_heads[p]=enemy_heads.get(p,0)+load
            for key,(q,load,role) in own[2].items():
                chosen=ACTIONS.index(acts.get(key,'NONE'))
                y[role=='PLANTER' and 1 or 0,q]=chosen
                if key in deadline:
                    d[q]=sum(1<<v for v in deadline[key])
                    count['deadline_n']+=1
                    count['deadline_match']+=chosen in deadline[key]
                if key in ambush:
                    a[q]=sum(1<<v for v in ambush[key])
                    count['ambush_n']+=1
                    count['ambush_match']+=chosen in ambush[key]
                if role=='COLLECTOR' and load<35:
                    count['light_turns']+=1
                    count['forward']+=DIST[q,foe_homes].min()<DIST[q,homes].min()
                    new=after[0]['observation']['players'][seat][2].get(key)
                    if new and new[0] in enemy_heads:
                        count['large_intercepts']+=1
            if own[0]>=min(cfg['recCollectorCost'],cfg['recPlanterCost']) and len(own[2])<cfg['workerLimit']:
                for key,q in own[1].items():y[2,q]=RECRUIT.index(acts.get(key,'NONE'))
            if obs['step']==0:
                bases=[own[1][k] for k in sorted(own[1])]
                opening=[RECRUIT.index(acts.get(k,'NONE')) for k in sorted(own[1])]
            if obs['step']==250:count['late_trees']=len(own[3])
            Y.append(y);D.append(d);H.append(a)
        stem=f"{r['id']}-{r['game']}-{seat}"
        np.savez_compressed(cache/'frames'/f'{stem}.npz',X=np.stack(X),Y=np.stack(Y),D=np.stack(D),H=np.stack(H))
        out.append(dict(stem=stem,id=r['id'],game=r['game'],seat=seat,style=style,layout=layout,
                        seed=cfg.get('randomSeed'),opening=opening,bases=bases,stats={k:int(v) for k,v in count.items()}))
    return out

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    a=parser.parse_args()
    source=json.loads((here/'sources.json').read_text())
    ids=[r['id'] for r in source['teachers']]
    (a.cache/'frames').mkdir(exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        outputs=pool.map(game,[(r,ids,a.cache) for r in source['games']],chunksize=2)
        rows=[r for batch in outputs for r in batch]
    bymap=collections.defaultdict(list)
    for r in rows:bymap[r['layout']].append(r)
    total=np.bincount([r['style'] for r in rows],minlength=5)
    goal=np.array([.7,.15,.15])[:,None]*total[None,:]
    counts=np.zeros_like(goal)
    for layout,rs in sorted(bymap.items(),key=lambda item:(-len(item[1]),item[0])):
        units=np.bincount([r['style'] for r in rs],minlength=5)
        change=(((counts+units-goal)**2-(counts-goal)**2)/np.maximum(goal,1)).sum(1)
        chosen=int(change.argmin())
        counts[chosen]+=units
        for r in rs:r['fold']=('train','valid','test')[chosen]
    for fold in ('train','valid','test'):
        assert len({r['style'] for r in rows if r['fold']==fold})==5
    (here/'splits.json').write_text(json.dumps(rows,indent=1)+'\n')
    print('Teacher seats per split:',counts.astype(int).tolist(),'unique layouts',len(bymap))

if __name__=='__main__':run()

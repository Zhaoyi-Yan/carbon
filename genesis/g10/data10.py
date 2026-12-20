"""Build horizon targets only after selecting public seats and grouping by initial map."""
from common10 import *
from concurrent.futures import ProcessPoolExecutor
from terms import _g10_terms


def init(base):
    global v
    v=load_agent(base)
    _g10_terms.__globals__.update(NB4=v.NB4,RING_DIST=v.RING_DIST)


def features(v,b,cfg):
    a=v._asset_pair(b,cfg)
    if len(a[0])==52:
        return a
    left=299-b.step
    alive=[{q:min(50-age,left) for q,age in p.values() if age<50} for p in b.trees]
    forest=set(alive[0])|set(alive[1])
    crew=[[(p,c) for p,c,k in w.values() if k=='COLLECTOR'] for w in b.workers]
    for i in range(2):
        stems=[p for p,c,k in b.workers[i].values() if k=='PLANTER']
        a[i]+=_g10_terms(b,crew[i],crew[1-i],tuple(b.bases[i].values()),stems,alive[i],alive[1-i],forest,left)
    return a


def process(job):
    path,game=job
    assert digest(path)==game['sha256']
    obj=json.loads(gzip.decompress(path.read_bytes()))
    frames,cfg=obj['steps'],obj['configuration']
    series,_,_=account(frames,cfg)
    assert len(frames)==300
    diff=lambda k:np.array([a.get(k,0)-b.get(k,0) for a,b in list(zip(*series))[0 if k=='cash' else 1:]])
    target=labels(diff('cash'),diff('bank'),diff('net'))
    first=frames[0][0]['observation']
    record={k:game[k] for k in ('match','game','seed','source','file','sha256','ids','seats')}
    record.update(layout=layout(first))
    data=[]
    for side in game['seats']:
        tr=v.BeliefTracker(side,[q for p in first['players'] for q in p[1].values()])
        for t,frame in enumerate(frames[:-1]):
            obs=dict(player=side,step=t,players=frame[0]['observation']['players'],
                     carbon=frame[side]['observation']['carbon'],trees=frame[0]['observation']['trees'])
            carbon,known=tr.update(obs)
            if t<12:continue
            b=v.SimState.from_obs(obs,carbon)
            data.append((features(v,b,cfg),target[t],t,side,b.cash[0]-b.cash[1]))
    return record,data


def run(dest,base,paths):
    write(dest/'local_paths.json',[str(p.resolve()) for p in paths])
    ranks=json.loads((ARCH/'ranks.json').read_bytes())
    elite={p['id'] for p in ranks['ranks'][:10]}
    now=json.loads((dest/'board.json').read_bytes())
    assert elite=={p['id'] for p in now['strategies'] if p['board']=='heavy' and p['board_rank']<=10}
    jobs=[]
    for game in readlog(ARCH/'top.jsonl.gz'):
        game['seats']=[i for i,uid in enumerate(game['ids']) if uid in elite]
        if game['seats']:
            jobs.append((paths[game['source']]/game['file'],game))
    records=[];xs=[];ys=[];turn=[];group=[];side=[];cash=[]
    with ProcessPoolExecutor(5,initializer=init,initargs=(base,)) as pool:
        for n,(record,data) in enumerate(pool.map(process,jobs)):
            records.append(record)
            for x,y,t,i,d in data:
                xs.append(x);ys.append(y);turn.append(t);group.append(n);side.append(i);cash.append(d)
    maps=sorted(set(r['layout'] for r in records))
    random.Random(480692).shuffle(maps)
    for r in records:
        i=maps.index(r['layout'])
        r['split']='test' if i<len(maps)//7 else 'valid' if i<2*(len(maps)//7) else 'train'
    write(dest/'manifest.json',records)
    x=np.array(xs,np.float32)
    old=v2(base,x)
    np.savez(dest/'data.npz',x=x,y=np.array(ys,np.float32),t=turn,index=group,side=side,cash=cash,old=old)
    print('prepared',len(records),len(maps),x.shape)


def v2(base,x):
    a=load_agent(base)
    return a._forecast(x[:,:,:40],a._V2_PARAMS)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:3]),list(map(Path,sys.argv[3:])))

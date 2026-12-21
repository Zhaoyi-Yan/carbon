"""One fresh split for all sizes. Historical data can only add training rows."""
from shared import *
import subprocess, shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

def pools(r,out):
    d=r/'genesis'
    return [(out/'current',out/'board.json',None),
            (d/'g9/top',d/'g9/now.json','e7f5e554b1ca0ace0954a994b9273c880fc628db'),
            (d/'g6-online-1220/latest',d/'g6-online-1220/board2.json',None),
            (d/'g6-online-1220/current',d/'g6-online-1220/board.json',None),
            (d/'g6/early',d/'g6/board.json','479b1112e11839bb549c6ec964f7cb10766f8b2b'),
            (r/'v2/replays',r/'v2/board.json',None),
            (r/'official-snapshot',r/'v2/board.json',None)]

def scan(task):
    source,row,ranks,path=task
    blob=path.read_bytes()
    doc=json.loads(gzip.decompress(blob))
    seq=doc['steps']
    if len(seq)!=300:return None
    assert [p[0] for p in seq[-1][0]['observation']['players']]==[row['scores'][k] for k in row['order']]
    return dict(id=row['id'],game=row['game'],file=row['file'],source=source,ranks=ranks,
                ids=[row['strategies'][k]['id'] for k in row['order']],
                layout=layout(seq[0][0]['observation']),seed=doc['configuration']['randomSeed'],
                sha256=hashlib.sha256(blob).hexdigest())

def manifest(r,out):
    meta=[]
    jobs=[]
    seen=set()
    for i,(data,board,sha) in enumerate(pools(r,out)):
        panel=read(board)
        top=[dict(id=p['id'],rank=p['board_rank'],name=p['name']) for p in panel['strategies']+panel['extra']
             if p['board']=='heavy' and p['board_rank']<=20]
        top.sort(key=lambda a:a['rank'])
        assert [p['rank'] for p in top]==list(range(1,21))
        ranks={p['id']:p['rank'] for p in top if not p['name'].lower().startswith('yan-')}
        if not sha:sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=data,text=True).strip()
        meta.append(dict(commit=sha,index=digest(data/'index.json'),board=digest(board),top=top))
        for g in read(data/'index.json'):
            key=(g['id'],g['game'])
            if key in seen or g['steps']!=299 or set(g['statuses'].values())!={'DONE'}:continue
            if any(s['name'].lower().startswith('yan-') for s in g['strategies'].values()):continue
            rr=[ranks.get(g['strategies'][slot]['id']) for slot in g['order']]
            if not any(rr):continue
            assert g['file']==f"replays/{g['id']}-{g['game']}.json.gz"
            f=data/g['file']
            if f.is_file():
                jobs.append((i,g,rr,f))
                seen.add(key)
    with ProcessPoolExecutor(5) as pool:
        rows=[a for a in pool.map(scan,jobs,chunksize=4) if a]
    groups={}
    for row in rows:
        a,b=row['id'],row['layout']
        merged=groups.get(a,{a})|groups.get(b,{b})
        for key in merged:groups[key]=merged
    fresh={min(groups[x['layout']]) for x in rows if x['source']==0}
    reserved={x['layout'] for x in read(ROOT/'experiments/orbit-v2/manifest.json')}
    # Keep evaluation maps unseen by the original G4 learner as well.
    seen_old={min(groups[x['layout']]) for x in rows if x['layout'] in reserved}
    ordered=sorted(fresh-seen_old)
    random.Random(615130).shuffle(ordered)
    n=len(ordered)//7
    assert n>=8
    splits={k:('valid' if j<n else 'test') for j,k in enumerate(ordered[:2*n])}
    records=[]
    for a in rows:
        part=splits.get(min(groups[a['layout']]),'train')
        if part!='train' and a['source']!=0:continue
        records.append(dict(**a,split=part))
    for k in ('layout','id','seed'):
        assert len(set((a[k],a['split']) for a in records))==len({a[k] for a in records})
    counts={}
    for name in ('recent','mixed'):
        for part in ('train','valid','test'):
            lines=[a for a in records if a['split']==part and (name=='mixed' or a['source']==0)]
            seats=sum(sum(bool(k) for k in x['ranks']) for x in lines)
            counts[name+'-'+part]=dict(games=len(lines),maps=len({a['layout'] for a in lines}),
                                      seats=seats,decisions=299*seats)
    locked(out/'sources.json',dict(sources=meta,counts=counts))
    locked(out/'manifest.json',records)
    print(counts,flush=True)

def make(out,r,base):
    import data,learn
    import numpy as np
    v=runtime(base)
    games=read(out/'manifest.json')
    paths=pools(r,out)
    for name in ('recent','mixed'):
        dest=out/name
        dest.mkdir(exist_ok=True)
        for split in ('train','valid','test'):
            if name=='mixed' and split!='train':
                for k in 'xyv':
                    p=dest/(split+'-'+k+'.npy')
                    if not p.exists():os.link(out/'recent'/p.name,p)
                continue
            marker=dest/(split+'.done')
            sha=digest(out/'manifest.json')
            if marker.exists():
                assert marker.read_text()==sha
                continue
            inputs=[dict(a,file=str(paths[a['source']][0]/a['file'])) for a in games
                    if a['split']==split and (a['source']==0 or name=='mixed')]
            data.MANIFEST=dest/(split+'.local.json')
            write(data.MANIFEST,inputs)
            learn.features(v,Path('.'),dest,split)
            assert len(np.load(dest/(split+'-x.npy'),mmap_mode='r'))==read(out/'sources.json')['counts'][name+'-'+split]['decisions']
            marker.write_text(sha)

if __name__=='__main__':
    out,r,base=map(Path,sys.argv[1:4])
    if '--encode' in sys.argv:make(out,r,base)
    else:manifest(r,out)

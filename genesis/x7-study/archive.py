"""Extract landmarks and the first liquidity interruption per side from existing games."""
from core import *
from concurrent.futures import ProcessPoolExecutor
import itertools

LANDMARKS=(30,40,50,55,60,65,75,80,85,100,125,150,180,200,220,250)
PATHS=['gx/evidence/actions.jsonl.gz']+[f'gx{n}/evidence/{name}.jsonl.gz'
       for n in (4,5,6,7) for name in ('screen','combination','holdout')
       if (HERE.parent/f'gx{n}/evidence/{name}.jsonl.gz').exists()]


def public_list(folder):
    snap=read(HERE.parent/'gx6/evidence/sources.json')
    assert sha(folder/'index.json')==snap['index']
    selected={p['id'] for p in snap['top']}
    entries=[r for r in read(folder/'index.json') if selected.intersection(
        pl['id'] for pl in r['strategies'].values())]
    assert len(entries)==len({(v['id'],v['game']) for v in entries})==172
    return [(folder/v['file'],v) for v in entries]


def inputs(folder):
    for name in PATHS:
        p=HERE.parent/name
        for i,g in enumerate(records(p)):
            split='holdout' if 'holdout' in name else 'earlier'
            yield split,name,i,g
    for i,(p,item) in enumerate(public_list(folder)):
        yield 'public',str(p),i,item


def snapshot(pls,ledger,idx):
    info=summary(pls[idx],ledger[idx])
    foes=[q for q,c,k in pls[1-idx][2].values() if k=='COLLECTOR' and c<=10]
    info['pressure']=sum(any(dist(b,q)<=1 for q in foes) for b in pls[idx][1].values())
    return info


def extract(job):
    split,name,idx,game=job
    public=split=='public'
    if public:
        doc=json.loads(gzip.decompress(Path(name).read_bytes()))
        cfg=doc['configuration']
        assert cfg['recCollectorCost']==cfg['recPlanterCost']==30 and cfg['smeltCost']==cfg['moveCost']==0
        assert cfg['plantCost']==cfg['seizeCost']==20 and cfg['playerTreeProtectiveNumber']==0
        seq=doc['steps']
        assert len(seq)==game['steps']+1 and doc['statuses']==['DONE','DONE']
        turns=len(seq)-1
        winner=max(range(2),key=lambda i:doc['rewards'][i]) if doc['rewards'][0]!=doc['rewards'][1] else None
        pl=seq[0][0]['observation']['players']
        assert all(a[0]==80 for a in pl)
        seed=cfg['randomSeed']
        source=dict(file=game['file'],hash=sha(Path(name)),players=[game['strategies'][k]['id'] for k in game['order']])
    else:
        source=dict(file=name,index=idx,players=[k['name'] for k in game['players']])
        turns,seed,winner=game['turns'],game['seed'],game['winner']
        if game['status']!='completed':
            return dict(source=source,split=split,seed=seed,excluded=game['status'])
        s,e,_=begin(seed)
    ledger=[Counter(),Counter()]
    points={}
    crises=[None,None]
    # Dynamic checkpoints for the first event are used only after it occurs.
    want=set(LANDMARKS)|{turns}
    if seed==SEED:
        want.update(range(1,turns+1))
    for t in range(1,turns+1):
        if public:
            pair=seq[t]
            new=pair[0]['observation']['players']
            account(pl,new,[p['action'] or {} for p in pair],ledger)
            pl=new
        else:
            pl=advance(s,e,ledger,*game['actions_and_post_cash'][t-1])
        for k in range(2):
            if 30<=t<=150 and crises[k] is None and not pl[k][3] and pl[k][0]<20 and pl[k][2]:
                crises[k]=t
                want.update(t+i for i in (0,10,20,30,50))
        if t in want:
            points[str(t)]=[snapshot(pl,ledger,i) for i in range(2)]
    if turns==299:
        assert winner==(None if pl[0][0]==pl[1][0] else int(pl[1][0]>pl[0][0]))
    else:
        eliminated=pl[1-winner]
        assert not eliminated[2] and not eliminated[3] and eliminated[0]<30
    return dict(split=split,source=source,turns=turns,seed=seed,winner=winner,crises=crises,points=points)


def save_batch(folder,out):
    jobs=list(inputs(folder))
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map(extract,jobs,chunksize=3))
    raw=b''.join((json.dumps(d,separators=(',',':'))+'\n').encode() for d in rows)
    target=out/'landmarks.jsonl.gz'
    if target.exists():
        assert gzip.decompress(target.read_bytes())==raw
    else:
        target.write_bytes(gzip.compress(raw,mtime=0))
    print(Counter((g['split'],g.get('excluded','ok')) for g in rows))


if __name__=='__main__':
    save_batch(*map(Path,sys.argv[1:3]))

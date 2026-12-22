"""Build map-disjoint economic targets from existing full games and paired continuations."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from runtime8 import _x8_features, _x8_history, _x8_public
HERE = Path(__file__).resolve().parent
GEN = HERE.parent
sys.path.insert(0,str(GEN/'x7-forward'))
from source import (Book, full_layout, read, sha, records, rows_for_forks, open_game, playlog)
from source6 import BASE, REV
SPLIT = GEN/'x7-forward/evidence/split.json'
EXTRA = GEN/'x7-mix/evidence/maps.json'
POOL = GEN/'x7-pool/evidence'
H = (6,10,20,30)
SEED = 83601
PART = ['train','validation','test']


def save(path,v):
    string = json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if path.is_file():
        assert read(path)==json.loads(string),path
    else:
        path.write_text(string)


def part(layout):
    k = int(hashlib.sha256(('gx8-v1|'+layout).encode()).hexdigest()[:8],16)%100
    return 'train' if k<75 else 'validation' if k<87 else 'test'


def encode(book,t,root):
    past = _x8_history(book.frames[max(0,root-2)],book.frames[root])
    return _x8_features(_x8_public(book.frames[t],book.paid[t]),t,past)


def labels(book,t):
    y = []
    for k in (0,1):
        row = []
        for h in H:
            if t+h>=len(book.frames):
                row.append([0.,0.,0.,0.])
            else:
                row.append([book.diff(t,h,k,'net'),book.diff(t,h,k,'bank'),book.tree(t,h,k),
                            book.diff(t,h,k,'hire')])
        y.append(np.array(row).T.flatten())
    return y, [int(t+h<len(book.frames)) for h in H]


def single(job):
    m,path = job
    book = open_game(job)
    if m['split']=='local':
        assert full_layout(Book(m['seed']).s[0].observation.full_carbon)==m['layout']
    frames = []
    for t in range(1,m['turns']-5,3):
        depth = 1+((m['seed']+t//3)%6)
        x = encode(book,t,max(0,t-depth))
        y,mask = labels(book,t)
        frames.append((x,y,mask))
    return frames


def archives():
    jobs = list(rows_for_forks())
    cases = read(POOL/'plan.json')['cases']
    screens = read(POOL/'screen.json')
    logs = list(records(POOL/'branches.jsonl.gz'))
    data = list(records(GEN/'gx/evidence/actions.jsonl.gz'))
    for case,s in zip(cases,screens,strict=True):
        c = case['options'][s['selected']]
        g = data[c['index']]
        assert g['seed']==c['seed']
        for other in ('Tingchao','G4','G6','Seaborgium','Deepseek'):
            arms = [r['steps'] for r in logs if r['id']==case['id'] and r['name']==other]
            meta = dict(panel='pool',case=case['id'],seed=c['seed'],side=c['seat'],t=c['t'],foe=other)
            jobs.append((meta,g['actions_and_post_cash'][:c['t']],arms))
    assert len(jobs)==250
    return jobs


def branch(job):
    m,prefix,arms = job
    seed,side,t = m['seed'],m['side'],m['t']
    assert t==len(prefix) and len(arms)==2 and arms[0][0][0][1-side]==arms[1][0][0][1-side]
    books = [playlog(seed,prefix+arm) for arm in arms]
    assert books[0].frames[t]==books[1].frames[t]
    # Pair loss uses realised changes from each leaf to that branch's future.
    # Both arms face the same first response, then both sides adapt independently.
    samples = []
    for j in range(1,7):
        pair = []
        for b in books:
            x = encode(b,t+j,t)
            y,mask = labels(b,t+j)
            pair.append((x,y,mask))
        samples.append(pair)
    return samples


def prepare(folder,paths):
    folder.mkdir(exist_ok=True,parents=True)
    sources = dict(zip(('public','check','extra'),paths,strict=True))
    games = read(SPLIT)+read(EXTRA)
    tasks,logs = [],{}
    for m in games:
        if m['split']=='local':
            p = m['source']
            if p not in logs:
                logs[p] = list(records(GEN/p))
            g = logs[p][m['index']]
            assert g['seed']==m['seed'] and g['status']=='completed'
            src = g['actions_and_post_cash']
        else:
            src = sources[m['split']]
        tasks.append((m,src))
    branches = archives()
    layouts = {m['seed']:m['layout'] for m in games}
    assert all(layouts[m['seed']]==m['layout'] for m in games)
    sources = [dict(source=m['split'],game=m['game'],seed=m['seed'],layout=m['layout'],
                    part=m.get('part',part(m['layout']))) for m in games]
    by_layout = {s['layout']:s['part'] for s in sources}
    assert all(by_layout[s['layout']]==s['part'] in PART for s in sources)
    for m,_,_ in branches:
        code = full_layout(Book(m['seed']).s[0].observation.full_carbon)
        assert layouts.setdefault(m['seed'],code)==code
        sources.append(dict(**m,source='fork',layout=code,part=by_layout.setdefault(code,part(code))))
    for k in ('seed','layout'):
        assert len({(s[k],s['part']) for s in sources})==len({s[k] for s in sources})
    save(folder/'manifest.json',sources)
    plan = dict(seed=SEED,horizons=H,labels=['net','bank','tree','hire'],parent=BASE,revision=REV,
                archive=str(sha(SPLIT)),extra=sha(EXTRA),forks=sha(POOL/'branches.jsonl.gz'),
                manifest=sha(folder/'manifest.json'),features=sha(HERE/'runtime8.py'),builder=sha(Path(__file__)),
                rule='Whole maps. Reuse Forward partitions, hash new layouts 75/12/13. '
                     'Learn from economic outcomes, no expert action targets. One leaf every three frames. '
                     'Matching old forks supply paired differences and auxiliary 6/10-step outcomes.')
    save(folder/'data-plan.json',plan)
    sets = {p:[] for p in PART}
    pairs = {p:[] for p in PART}
    with ProcessPoolExecutor(6) as pool:
        for m,seq in zip(sources[:len(tasks)],pool.map(single,tasks,chunksize=5),strict=True):
            sets[m['part']].extend(seq)
        for m,seq in zip(sources[len(tasks):],pool.map(branch,branches,chunksize=4),strict=True):
            pairs[m['part']].extend(seq)
    counts = {}
    for p in PART:
        rows = sets[p]
        alt = [x for pair in pairs[p] for x in pair]
        a,b,c = (np.asarray(z,np.float32) for z in zip(*(rows+alt)))
        assert a.shape[1:]==(2,60) and b.shape[1:]==(2,16) and c.shape[1:]==(4,)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        np.testing.assert_allclose(b[:,:,:4],b[:,:,4:8]+b[:,:,8:12]-b[:,:,12:],atol=.001)
        dest = folder/(p+'.npz')
        np.savez_compressed(dest,x=a,y=b,mask=c,ordinary=len(rows))
        counts[p]=dict(positions=len(rows),pairs=len(alt)//2,files=sha(dest),
                       games=sum(s['source']!='fork' and s['part']==p for s in sources),
                       layouts=len({s['layout'] for s in sources if s['part']==p}))
    save(folder/'counts.json',counts)
    print(counts)


if __name__=='__main__':
    prepare(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))

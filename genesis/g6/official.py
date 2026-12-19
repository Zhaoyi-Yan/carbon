"""Reconstruct public G4 losses. Keep the original first reply, then use V2."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from common6 import *
from forks6 import task, save, init, step, reset

ONLINE='212398c8e2304a47b829f331598f5dcb'
SNAPSHOT='479b1112e11839bb549c6ec964f7cb10766f8b2b'


def layout(obs):
    key=[15,obs['full_carbon'],[sorted(p[1].values()) for p in obs['players']]]
    return hashlib.sha256(json.dumps(key,separators=(',',':')).encode()).hexdigest()


def replay(pool,job):
    path=pool/job['file']
    obj=json.loads(gzip.decompress(path.read_bytes()))
    frames=obj['steps']
    assert len(frames)==300 and job['steps']==299
    obs=frames[0][0]['observation']
    side=next(i for i,k in enumerate(job['order']) if job['strategies'][k]['id']==ONLINE)
    key=job['order'][side]
    rival=job['order'][1-side]
    log=[]
    for frame in frames[1:]:
        log.append([[entry['action'] or {} for entry in frame],
                    [p[0] for p in frame[0]['observation']['players']]])
    assert log[-1][1]==[job['scores'][k] for k in job['order']]
    result=dict(seed=obj['configuration']['randomSeed'],side=side,initial=obs['full_carbon'],
                id=job['id'],file=job['file'],sha256=digest(path),opponent=job['strategies'][rival]['name'],
                winner=side if job['scores'][key]>job['scores'][rival] else 1-side,
                layout_sha256=layout(obs),actions_and_post_cash=log)
    return result


def losses(pool):
    return [replay(pool,g) for g in json.loads((pool/'index.json').read_bytes())
            if any(s['id']==ONLINE and g['scores'][k]<g['scores']['a' if k=='b' else 'b']
                   for k,s in g['strategies'].items()) and g['steps']==299]


def turns(g):
    s=g['side']
    # Retrospective root selection only. Future losses never enter features.
    margins=[0.]+[c[s]-c[1-s] for _,c in g['actions_and_post_cash']]
    return [max(range(a,b),key=lambda i:margins[i]-margins[i+20])
            for a,b in ((15,42),(43,85),(86,158),(159,239))]+[279]


if __name__=='__main__':
    current,older,dest,pool=map(Path,sys.argv[1:])
    games=losses(pool)
    assert len(games)==9
    for g in games:
        st,env=reset(g)
        for actions,cash in g['actions_and_post_cash']:
            assert step(st,env,actions)==cash
    save(games,dest/'online.jsonl.gz')
    jobs=[(g,t) for g in games for t in turns(g)]
    with ProcessPoolExecutor(6,initializer=init,initargs=(current,older)) as group:
        rows=list(group.map(task,jobs))
    save(rows,dest/'online-forks.jsonl.gz')
    print(len(rows),sum(bool(r['branches']) for r in rows))

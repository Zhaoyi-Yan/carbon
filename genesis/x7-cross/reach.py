"""Post-hoc contact audit on archived moves only. No policy calls and no new branches."""
from design import *
from collections import defaultdict
import json
import gzip

def contact(p,f,a,enemy,u):
    q,c,_=p[2][u]
    z=step(q,a.get(u))
    # A newly hired enemy on its own base could add a blocker. These targets never enter it.
    assert z not in f[1].values()
    reachable=[v for v,y,k in carriers(f) if k<=c and dist(z,y)<=1]
    landed=[v for v,y,k in carriers(f) if k<=c and step(y,enemy.get(v))==z]
    assert set(landed)<=set(reachable)
    return dict(dest=z,exposed=bool(reachable),contact=bool(landed))

def inspect(job):
    (file,index,foe,i,g),matches=job
    s,e,v=begin(g['seed'])
    out=[]
    for t,(orders,post) in enumerate(g['actions_and_post_cash']):
        for c in matches:
            if c['t']!=t:
                continue
            ps=s[0].observation.players
            a=orders[i]
            p,f=ps[i],ps[1-i]
            for which,u in enumerate(c['units']):
                arm=dict(press='press',convoy='pair',restore='restore')[c['test']]
                edited=intervene(c,arm,0,p,f,a)
                assert edited.get(u)!=a.get(u)
                info=dict(file=file,index=index,seed=g['seed'],foe=foe,seat=i,t=t,
                          task=('second' if which else c['test']),unit=u,load=round(p[2][u][1],4))
                for name,proposed in [('recorded',a),('edited',edited)]:
                    info[name]=contact(p,f,proposed,orders[1-i],u)
                out.append(info)
        if t==max(c['t'] for c in matches):
            break
        advance(s,e,v,orders,post)
    return out

if __name__=='__main__':
    targets=defaultdict(list)
    for c in records(OUT/'openings.jsonl.gz'):
        if c['units']:
            targets[c['file'],c['index']].append(c)
    path=OUT/'contacts.jsonl.gz'
    if '--verify' not in sys.argv:
        jobs=[(job,targets[job[:2]]) for job in games() if job[:2] in targets]
        assert len(jobs)==len(targets)
        with ProcessPoolExecutor(5) as pool:
            rows=[x for results in pool.map(inspect,jobs,chunksize=3) for x in results]
        raw=b''.join(json.dumps(r,separators=(',',':')).encode()+b'\n' for r in rows)
        if path.exists():
            assert gzip.decompress(path.read_bytes())==raw
        else:
            path.write_bytes(gzip.compress(raw,mtime=0))
    rows=list(records(path))
    assert len(rows)==sum(len(c['units']) for group in targets.values() for c in group)
    expect={(c['file'],c['index'],c['t'],u) for group in targets.values()
            for c in group for u in c['units']}
    assert expect=={(r['file'],r['index'],r['t'],r['unit']) for r in rows}
    assert all(not r[k]['contact'] or r[k]['exposed'] for k in ('recorded','edited') for r in rows)
    counts={'restore':(23,17,0,0,6,3),'press':(477,91,55,22,224,120),
            'convoy':(363,87,1,1,165,91),'second':(363,87,0,0,55,20)}
    for task,expected in counts.items():
        subset=[z for z in rows if z['task']==task]
        actual=(len(subset),len({z['seed'] for z in subset}),
                *(sum(z[k][m] for z in subset) for k in ('recorded','edited') for m in ('exposed','contact')))
        assert actual==expected
        print(task,actual)

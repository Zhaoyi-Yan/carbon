"""Record the independent check for the predeclared second pass, plus diagnostic reruns."""
from batch import (OUT,GEN,USED,build,sha,read,write,save,records,targets,ProcessPoolExecutor,
                   H,FLAGS,Path,gzip,json,sys)
from lanes import predict
from crossing import predict2
import numpy as np
from score import emit,metrics

SOURCE=read(GEN/'gx/evidence/sources.json')['sources'][2]
FIXED=dict(method='final',initial=sha(OUT/'protocol.json'),code=sha(OUT.parent/'crossing.py'),
           index=SOURCE['index'],snapshot=SOURCE['commit'],filter='DONE, >=40 turns, exclude all earlier seeds, studies and files',
           primary=read(OUT/'protocol.json')['primary'],guardrails=read(OUT/'protocol.json')['guardrails'],
           test='check',reused=['public','local','extra'])
def jobs(old,folder):
    overlap=USED|{g['seed'] for g in old}
    files={g['source'] for g in old}
    assert sha(folder/'index.json')==SOURCE['index']
    for ent in read(folder/'index.json'):
        if ent['file'] in files or ent['steps']<40 or any(x!='DONE' for x in ent['statuses'].values()):
            continue
        path=folder/ent['file']
        seed=json.loads(gzip.decompress(path.read_bytes()))['configuration']['randomSeed']
        if seed in overlap:
            continue
        overlap.add(seed)
        files.add(ent['file'])
        yield dict(split='public',source=ent['file'],path=str(path),seed=seed,sha=sha(path),
                   players=[ent['strategies'][k]['name'] for k in ent['order']],
                   versions=[ent['strategies'][k]['id'] for k in ent['order']])

def run(job):
    gid,item,recheck=job
    p,a,flows,cash=build(item)
    meta=dict(game=gid,turns=len(a),bases=[b for pl in p[0] for b in sorted(pl[1].values())],
              **{k:v for k,v in item.items() if k not in ('game','path','turns','bases')})
    rows=[]
    for t in range(30,len(a)-9,5):
        def flat(x):
            return [round(v,4) for row in x for v in row]
        f=predict2(p[t-6:t+1])
        r=dict(game=gid,t=t,**{key:flat(x) for key,x in f.items()})
        if not recheck:
            y=targets(t,p,flows,cash)
            prior,flags,_=predict(p[t-6:t+1])
            assert y['route']==r['old']
            r.update(truth=y['actual'],safe=y['safe'],flags=[sum(1<<n for n,k in enumerate(FLAGS) if z[k]) for z in flags],
                     **{key:flat(x) for key,x in prior.items() if key not in ('old','cargo')})
        rows.append(r)
    return meta,rows

def rebuild(sparse,current,folder):
    from replay import inputs
    old=read(OUT/'games.json')
    alljobs=list(inputs(sparse))
    for g in old[len(alljobs):]:
        p=current/g['source']
        assert sha(p)==g['sha']
        alljobs.append({**g,'split':'public','path':str(p)})
    alljobs.extend(jobs(old,folder))
    with ProcessPoolExecutor(5) as pool:
        bundles=list(pool.map(run,[(gid,x,gid<len(old)) for gid,x in enumerate(alljobs)],chunksize=3))
    meta=[dict(g,split='check') for g,_ in bundles[len(old):]]
    rows=[r for _,group in bundles for r in group]
    legacy=list(records(OUT/'panel.jsonl.gz'))
    assert len(legacy)==sum(len(b) for _,b in bundles[:len(old)])
    # Only store actual changes in the reused panels.
    for r,s in zip(rows,legacy):
        assert (r['game'],r['t'],r['old'])==(s['game'],s['t'],s['old'])
        del r['old']
        for n in ['gates','motion','final']:
            r[n]=[v if v!=w else None for v,w in zip(r[n],s['old'])]
    write(OUT/'check_games.json',meta)
    save(OUT/'confirmation.jsonl.gz',rows)

def analyze():
    assert read(OUT/'revision.json')==FIXED
    old=read(OUT/'games.json')
    test=read(OUT/'check_games.json')
    assert not {r['seed'] for r in test} & ({r['seed'] for r in old}|USED)
    assert len({r['seed'] for r in test})==len(test)
    assert not {r['source'] for r in test} & {r['source'] for r in old}
    meta=old+test
    delta=list(records(OUT/'confirmation.jsonl.gz'))
    assert len(delta)==sum(len(range(30,g['turns']-9,5)) for g in meta)
    for r,s in zip(delta,records(OUT/'panel.jsonl.gz')):
        assert (r['game'],r['t'])==(s['game'],s['t'])
        r.update(s)
        for method in ('gates','motion','final'):
            r[method]=[v if v is not None else w for v,w in zip(r[method],s['old'])]
    errors=[]; gaps=[]; guardrails=[]; diffs=[]
    for split in ('public','local','extra','check'):
        subset=[r for r in delta if meta[r['game']]['split']==split]
        seeds=np.unique([meta[r['game']]['seed'] for r in subset],return_inverse=True)[1]
        n=seeds.max()+1
        boot=np.random.default_rng(231).multinomial(n,np.ones(n)/n,size=2000)
        flags=np.array([r['flags'] for r in subset])
        press=flags&1!=0
        methods=('old','half','lane','exchange','combined','gates','motion','final')
        cube={k:np.array([r[k] for r in subset]).reshape(len(subset),3,4) for k in (*methods,'truth','safe')}
        assert np.max(abs(cube['old']-cube['final']).transpose(1,0,2)[:,~press])<1.e-5
        for j,h in enumerate(H):
            for y in ('truth','safe'):
                true=cube[y][:,j]
                tags=dict(panel=split,h=h,target=y)
                for group,mask in [('pressed',press),('all',np.ones_like(press))]:
                    data={key:metrics(cube[key][:,j][mask],true[mask]) for key in methods}
                    for key,v in data.items():
                        errors.append(dict(**tags,group=group,method=key,**v))
                    if h==5 and y=='truth' and group=='pressed':
                        m=data['final']
                        guardrails.append(dict(panel=split,mae=int(m['mae']<min(m['truth'],data['old']['mae'],data['half']['mae'])),
                             bias=int(abs(m['bias'])<=10),big=int(m['big_mae']<=data['old']['big_mae']+10),
                             global_mae=int(abs(cube['final'][:,j]-true).mean()<=abs(cube['old'][:,j]-true).mean())))
                        idx=np.repeat(seeds,4)[mask.ravel()]
                        den=boot@np.bincount(idx,minlength=n)
                        for other in methods[:-1]:
                            gain=(abs(cube[other][:,j]-true)-abs(cube['final'][:,j]-true))[mask]
                            lo,hi=np.quantile((boot@np.bincount(idx,weights=gain,minlength=n))/den,[.025,.975])
                            diffs.append(dict(panel=split,baseline=other,mae_gain=gain.mean(),lower=lo,upper=hi))
                involved=press.any(1)
                def gap(x):
                    return (x[:,:2].sum(1)-x[:,2:].sum(1))[involved]
                obs=gap(true)
                for m in ('old','combined','final'):
                    pred=gap(cube[m][:,j])
                    chosen=abs(pred)>=30
                    gaps.append(dict(**tags,method=m,n=len(obs),gap_mae=abs(pred-obs).mean(),
                         coverage=chosen.mean(),correct=(obs[chosen]*pred[chosen]>0).mean(),
                         ties=(obs[chosen]==0).mean()))
    for name,data in [('revision_errors',errors),('revision_gaps',gaps),('revision_gates',guardrails),('revision_gain',diffs)]:
        emit(name,data)
    print('Verified',len(test),'additional games,',len(delta),'total windows.')

if __name__=='__main__':
    if '--verify' not in sys.argv:
        write(OUT/'revision.json',FIXED)
        rebuild(*map(Path,sys.argv[1:4]))
    analyze()

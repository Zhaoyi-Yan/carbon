"""Isolated arena, predeclared selection and audit. The runner never reads standings live."""
from plan11 import *
from actor11 import filename,materialize
from concurrent.futures import ProcessPoolExecutor
import audit as x10audit
import arena, multiprocessing as mp, gzip,csv,io,json

def schedule(stage):
    spec=read(E/'plan.json')
    specmaps=[r for r in spec['maps'] if r['split']==stage]
    labels=VERSIONS.copy() if stage=='screen' else [read(E/'gate.json')['confirm']]
    assert stage in ('screen','confirm') and labels[0]
    count=spec[stage]['nmaps']
    assert len(specmaps)==sum(count)
    hashes={foe:WEIGHTS[foe] for foe in FOES}
    for label in labels:
        release=read(E/('release-'+label+'.json'))
        smoke=read(E/('smoke-'+label+'.json'))
        assert release['sha256']==smoke['sha256'] and smoke['no_fallback'] and release['size']<10_000_000
        hashes['X11-'+label]=release['sha256']
    tasks=[];start=0
    for j,foe in enumerate(FOES):
        runs=[]
        active=['X11-'+l for l in labels]
        if j and stage=='screen':active.append('X10')
        for maprow in specmaps[start:start+count[j]]:
            for name in active:
                for k in range(2):
                    runs.append(dict(name=name,foe=foe,seat=k,seed=maprow['seed'],layout=maprow['layout']))
        start+=count[j]
        random.Random(98110305+j).shuffle(runs)
        for x in runs:tasks.append(dict(index=len(tasks),**x))
    assert len(tasks)==(100 if stage=='screen' else 40)
    return dict(stage=stage,plan=sha(E/'plan.json'),script=sha(Path(__file__)),labels=labels,workers=5,hashes=hashes,jobs=tasks)

def rawfile(stage,job):
    return W/stage/('%03d.json'%job['index'])

def play(args):
    stage,job=args
    p=rawfile(stage,job)
    if p.exists():return
    hashes=read(E/(stage+'-schedule.json'))['hashes']
    keys=[job['name'],job['foe']][::1-2*job['seat']]
    def path(k):return FILES[k] if k in FOES else filename(k[4:])
    seats=arena.parse_strategies([f'{k}={path(k)}' for k in keys])
    assert all(v.sha256==hashes[v.name] for v in seats)
    game=arena.run_game((seats,job['seed'],300,True))
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(game,allow_nan=False,separators=(',',':')))
    tmp.replace(p)

def run(stage):
    pin()
    meta=schedule(stage)
    save(E/(stage+'-schedule.json'),meta)
    (W/stage).mkdir(exist_ok=True)
    with ProcessPoolExecutor(meta['workers'],mp_context=mp.get_context('spawn')) as pool:
        for foe in FOES:
            list(pool.map(play,[(stage,x) for x in meta['jobs'] if x['foe']==foe]))
    files=[rawfile(stage,j) for j in meta['jobs']]
    assert all(f.exists() for f in files)
    dest=E/(stage+'-actions.jsonl.gz')
    if not dest.exists():
        tmp=dest.with_suffix('.part')
        with gzip.GzipFile(filename=str(tmp),mode='wb',mtime=0) as out:
            for p in files:out.write(p.read_bytes()+b'\n')
        tmp.replace(dest)
    print(stage,'arena closed',flush=True)

def points(rows):
    return sum(1. if r['outcome']=='W' else .5 if r['outcome']=='D' else 0. for r in rows)

def metrics(rows):
    full=[r for r in rows if r['pair']]
    return dict(n=len(rows),all=x10audit.wdl(rows),valid=len(full),paired=x10audit.wdl(full),points=points(full),
        margin=x10audit.mean(r['margin'] for r in full),slow=sum(r['slow'] for r in rows),
        calls=sum(r['calls'] for r in rows),ms=1000*sum(r['seconds'] for r in rows)/max(1,sum(r['calls'] for r in rows)),
        max_ms=1000*max(r['max_seconds'] for r in rows))

def audit(stage):
    benchmark.configure_engine()
    from zerosum_env.envs.carbon import carbon
    engine=arena.engine_fingerprint(carbon)
    meta=schedule(stage)
    dest=E/(stage+'-actions.jsonl.gz')
    assert meta==read(E/(stage+'-schedule.json'))
    with gzip.open(dest) as f:games=list(map(json.loads,f))
    assert len(games)==len(meta['jobs'])
    rows=[]
    for j,g in zip(meta['jobs'],games):
        x10audit.NAME=j['name']
        rows.append(dict(name=j['name'],**x10audit.replay(j,g,meta['hashes'],engine)))
    actors={}
    for name in sorted({r['name'] for r in rows}):
        sub=[r for r in rows if r['name']==name]
        by={}
        for foe in FOES:
            sel=[r for r in sub if r['opponent']==foe]
            if not sel:continue
            by[foe]=x10audit.summary(sel)
            by[foe].update(metrics(sel))
        actors[name]=dict(versus=by,**metrics(sub))
    f=io.StringIO()
    writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    csvpath=E/(stage+'-games.csv')
    if csvpath.exists():assert csvpath.read_text()==f.getvalue()
    else:csvpath.write_text(f.getvalue())
    save(E/(stage+'-results.json'),dict(schedule=sha(E/(stage+'-schedule.json')),rows=sha(csvpath),
          engine=engine,archive=sha(dest),audit=sha(GEN/'gx10/audit.py'),players=actors))

def select():
    results=read(E/'screen-results.json')['players']
    reason={}
    for label in 'NABCR':
        m=results['X11-'+label];base=m['versus']['X10']
        valid=m['valid']==m['n'] and not m['all']['fault']
        reason[label]=dict(all_swaps=valid,base_points=base['points'],base_margin=base['margin'],
            ahead=bool(valid and base['points']>base['n']/2 and base['margin']>0),score=m['points'],mean=m['margin'])
    complete=all(reason[k]['all_swaps'] for k in 'NR')
    passing=[k for k in 'ABC' if complete and reason[k]['ahead'] and
             reason[k]['score']>max(reason[n]['score'] for n in 'NR')]
    choice=''.join(passing)
    if not choice:
        possible=[k for k in 'ABC' if reason[k]['ahead']]
        if possible:choice=max(possible,key=lambda k:(reason[k]['score'],reason[k]['base_points'],reason[k]['mean']))
    res=dict(source=sha(E/'screen-results.json'),decisions=reason,passed=passing,confirm=choice,exploratory=not passing)
    save(E/'gate.json',res)
    return choice

def verify():
    pin()
    assert sha(HERE/'plan11.py')==read(E/'plan.json')['script']
    for label in VERSIONS:materialize(label)
    audit('screen')
    choice=select()
    if choice:
        materialize(choice);audit('confirm')
    assert (E/'test.json').exists()
    print('All bundles reproduced and every reference trajectory replayed.')

if __name__=='__main__':
    if '--verify' in sys.argv:verify()
    else:
        from fit11 import fit,test
        fit(VERSIONS)
        run('screen');audit('screen');choice=select()
        if choice:
            if len(choice)>1:fit([choice])
            run('confirm');audit('confirm')
        test()
        print('Batch finished; held-out metrics saved.')

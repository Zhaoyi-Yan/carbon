"""Lock the panel and predictions before any scoring. Offline reconstruction only."""
from lanes import ROOT,H,NAMES,FLAGS,predict,fleet,D,centers
from panel import inputs,build,targets,save,read,write,records,sha,GEN,USED,trace,step
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import json,gzip,sys

OUT=ROOT/'evidence'
BANK=GEN/'x7-bank/evidence'
FRESH=read(GEN/'gx/evidence/sources.json')['sources'][0]
PLAN=dict(forecast_sha=sha(ROOT/'lanes.py'),old=sha(GEN/'x7-bank/forecast.py'),
    old_forecasts=sha(BANK/'forecasts.jsonl.gz'),extra_commit=FRESH['commit'],extra_index=FRESH['index'],
    samples='previous 172 public and 136 local; gx/current independent replay set excluding duplicate identities/seeds and X7 studies',
    names=NAMES,flags=FLAGS,horizons=H,history='previous 6 frames and current players only',
    primary='pressed 5-step all credits per base; MAE, mean bias, RMSE, zero and >=100 strata',
    guardrails='per panel: MAE lower than old, half, zero; absolute bias <=10; MAE on >=100 no worse than old+10; overall MAE no higher',
    secondary='existing cargo; gap; 3 and 10 steps; ablate release and marked-load terms; compare non-pressure',
    sensitivity='paired resampling by seed, fixed 2000 bootstrap draws',
    decision='diagnostics only; no search, tuning, matches, training or deployment')

def panel(sparse,current):
    data=list(inputs(sparse))
    old=read(BANK/'games.json')
    assert len(old)==len(data)==308
    blocked=USED|{r['seed'] for r in old}
    files={r['source'] for r in old}
    assert sha(current/'index.json')==FRESH['index']
    for r in read(current/'index.json'):
        if r['file'] in files or r['steps']<40 or list(r['statuses'].values())!=['DONE','DONE']:
            continue
        path=current/r['file']
        doc=json.loads(gzip.decompress(path.read_bytes()))
        seed=doc['configuration']['randomSeed']
        if seed in blocked:
            continue
        blocked.add(seed)
        files.add(r['file'])
        data.append(dict(split='public',extra=True,source=r['file'],path=str(path),seed=seed,sha=sha(path),
                         players=[r['strategies'][k]['name'] for k in r['order']],
                         versions=[r['strategies'][k]['id'] for k in r['order']]))
    return data

def known_loot(p,flows,t):
    # Scoring only. No order or transfer label is passed to the forecaster.
    held={}
    for n in range(t-6,t):
        nxt=Counter()
        for i in (0,1):
            for u,(x,c) in fleet(p[n][i]).items():
                if c<=0:
                    continue
                kind,k,w,rate=flows[n][u]
                if kind=='carry':
                    nxt[w]+=(c if i!=k else held.get(u,0.))*rate
        held=nxt
    return held

def recent_exchanges(p,a,t,bases):
    actual=[False]*4
    for n in (t-2,t-1):
        landings={}
        for i in (0,1):
            for u,(x,c) in fleet(p[n][i]).items():
                if c==0 and u not in p[n+1][i][2]:
                    y=step(x,a[n][i].get(u))
                    landings.setdefault(y,[]).append((i,x))
        for y,cars in landings.items():
            if {i for i,x in cars}=={0,1} and y not in bases:
                for j,b in enumerate(bases):
                    if any(i!=j//2 and D[x][b]<=2 for i,x in cars):
                        actual[j]=True
    return actual

def one(job):
    gid,item=job
    p,a,flows,cash=build(item)
    bases=centers(p[0])
    meta=dict(game=gid,turns=len(a),bases=bases,**{k:v for k,v in item.items() if k not in ('game','path','extra')})
    if item.get('extra'):
        meta['split']='extra'
    rows=[]
    marks=[]
    for t in range(30,len(a)-max(H)+1,5):
        forecasts,flags,tags=predict(p[t-6:t+1])
        y=targets(t,p,flows,cash)
        def flat(z):
            return [round(v,4) for row in z for v in row]
        assert flat(forecasts['old'])==y['route']
        assert [x['pressed'] for x in flags]==y['press']
        actual=recent_exchanges(p,a,t,bases)
        truth=known_loot(p,flows,t)
        for j,u,mark,prior,proposed in tags:
            real=truth.get(u,0.)
            if max(mark,real)<=1.e-5:
                continue
            s=j//2
            assert real<=p[t][s][2][u][1]+.00001
            path=trace(flows,t,u,s,real,(5,))[5]
            paid=path['bank'][j] if not path['lost'] else 0.
            marks.append([gid,t,j,u,*[round(x,5) for x in (mark,real,prior*real,proposed*real,paid)]])
        rows.append(dict(game=gid,t=t,truth=y['actual'],safe=y['safe'],was_trade=actual,
                      flags=[sum((1<<n)*int(f[k]) for n,k in enumerate(FLAGS)) for f in flags],
                      **{key:flat(data) for key,data in forecasts.items()}))
    return meta,rows,marks

def verify(games,rows):
    assert games[:308]==read(BANK/'games.json')
    assert len({g['seed'] for g in games[308:]})==len(games)-308
    assert not {g['seed'] for g in games[308:]} & (USED|{g['seed'] for g in games[:308]})
    assert len(rows)==sum(len(range(30,g['turns']-9,5)) for g in games)
    old=list(records(BANK/'forecasts.jsonl.gz'))
    assert len([r for r in rows if r['game']<308])==len(old)
    for a,b in zip(rows,old):
        assert (a['game'],a['t'],a['truth'],a['safe'],a['old'])==(b['game'],b['t'],b['actual'],b['safe'],b['route'])
        assert [bool(v&1) for v in a['flags']]==b['press']

if __name__=='__main__':
    if '--verify' in sys.argv:
        assert read(OUT/'protocol.json')==json.loads(json.dumps(PLAN))
        games=read(OUT/'games.json')
        rows=list(records(OUT/'panel.jsonl.gz'))
        verify(games,rows)
    else:
        write(OUT/'protocol.json',PLAN)
        jobs=panel(*map(Path,sys.argv[1:3]))
        with ProcessPoolExecutor(5) as pool:
            bundles=list(pool.map(one,enumerate(jobs),chunksize=3))
        games=[g for g,_,_ in bundles]
        rows=[r for _,group,_ in bundles for r in group]
        verify(games,rows)
        write(OUT/'games.json',games)
        save(OUT/'panel.jsonl.gz',rows)
        save(OUT/'marks.jsonl.gz',[m for _,_,group in bundles for m in group])
    print(Counter(g['split'] for g in games),len(rows),'windows verified')

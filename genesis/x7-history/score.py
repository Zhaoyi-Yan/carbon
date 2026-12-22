"""Fixed archive lookup, paired by state. Report only after both panels finish."""
from history import (np,sys,OUT,TRAJ,PUBLIC,EVENTS,AMOUNTS,HISTORY,LABELS,TIE,N,SEED,
                     read,records,protocol,roster,tactics,json,sha)
from scoring import distribution
import csv
import io

RULES = ['board',*LABELS,'permuted20']
FIELDS = ['events',*EVENTS,*AMOUNTS]


def table(name, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    p = OUT/(name+'.csv')
    if '--write' in sys.argv and not p.exists():
        p.write_text(buf.getvalue())
    assert p.read_text()==buf.getvalue(),name


def matches(d,games,bad):
    # Rank only by current context. Limit to one reference window per game.
    d[bad] = np.inf
    width = min(N*4,len(d))
    while True:
        indices = np.argpartition(d,width-1)[:width]
        cut = max(d[indices])
        if np.isfinite(cut):
            indices = np.flatnonzero(d<=cut)
        ids = indices[np.lexsort((indices,d[indices]))]
        first = np.unique(games[ids],return_index=True)[1]
        if len(first)>=N:
            result = ids[np.sort(first)[:N]]
            assert np.isfinite(d[result]).all()
            return result
        assert width<len(d)
        width = min(width*2,len(d))


def lookup(meta,idx,x,h,yref,ref,test):
    # No test labels are passed. Exclude both strategies even when seats are reversed.
    a = x[ref]
    norms = (a*a).sum(axis=1)
    games = idx[ref,0]
    deny = {}
    for g in set(games):
        for v in meta[g]['versions']:
            deny.setdefault(v,set()).add(g)
    masks = {}
    pred = []
    rng = np.random.default_rng(SEED)
    for j in range(0,len(test),96):
        batch = test[j:j+96]
        dist = norms[None,:]-2*x[batch]@a.T
        neighbors = []
        for b,row in zip(batch,dist):
            ids = tuple(meta[idx[b,0]]['versions'])
            if ids not in masks:
                banned = set().union(*(deny.get(v,set()) for v in ids))
                masks[ids] = np.isin(games,list(banned))
            neighbors.append(matches(row,games,masks[ids]))
        z = np.array(neighbors)
        gap = h[ref[z]] - h[batch,None]
        w = np.exp(-np.sum(gap**2,axis=-1)/8)
        w = TIE/N+(1-TIE)*w/w.sum(axis=1,keepdims=True)
        perm = rng.permuted(w[:,:,LABELS.index('past20')],axis=1)
        weights = np.concatenate((np.full((*z.shape,1),1/N),w,perm[:,:,None]),axis=2)
        np.testing.assert_allclose(weights.sum(axis=1),1,atol=1e-9)
        pred.append(weights.transpose(0,2,1)@yref[z])
    return np.concatenate(pred)


def grouped(values,keys):
    ids,ix = np.unique(keys,return_inverse=True)
    out = np.zeros((len(ids),*values.shape[1:]))
    np.add.at(out,ix,values)
    return ids,out/np.bincount(ix).reshape((-1,)+(1,)*(values.ndim-1))


def estimates(panel,values,keys,methods,fields,rows,detail,compare,denom=None):
    ids,means = grouped(values,keys)
    n = len(ids)
    if denom is None:
        denom = np.ones(n)
    assert len(denom)==n
    boot = np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=3000)
    scores = means.sum(axis=0)/sum(denom)
    for a,base in compare:
        diff = means[:,a]-means[:,base]
        lo,hi = np.quantile((boot@diff)/(boot@denom)[:,None],[.025,.975],axis=0)
        for j,name in enumerate(fields):
            rows.append(dict(panel=panel,metric=name,maps=n,n=len(keys) if panel!='paths' else int(sum(denom)),
                             rule=methods[a],base=methods[base],value=scores[a,j],control=scores[base,j],
                             delta=scores[a,j]-scores[base,j],lo=lo[j],hi=hi[j]))
    if detail is not None:
        for g,v,div in zip(ids,means,denom):
            for m,arr in zip(methods,v):
                detail.append(dict(panel=panel,seed=int(g),rule=m,divisor=div,**dict(zip(fields,arr))))


def teams(meta,idx,x,h,y):
    sets = np.array([meta[k]['split'] for k in idx[:,0]])
    ref = np.flatnonzero(np.isin(sets,['public','check']))
    test = np.flatnonzero(np.isin(sets,['extra','local']))
    assert len(ref)+len(test)==len(y)
    forecast = lookup(meta,idx,x,h,y[ref],ref,test)
    assert forecast.shape==(len(test),len(RULES),len(EVENTS)+len(AMOUNTS))
    assert np.isfinite(forecast).all()
    delta = forecast-y[test,None]
    events = delta[:,:,:len(EVENTS)]**2
    loss = np.concatenate((events.mean(axis=2,keepdims=True),events,np.abs(delta[:,:,len(EVENTS):])),axis=2)
    rows,detail = [],[]
    seeds = np.array([meta[k]['seed'] for k in idx[test,0]])
    ref_versions = {v for j in set(idx[ref,0]) for v in meta[j]['versions']}
    fresh = np.array([meta[g]['versions'][i] not in ref_versions for g,i,t in idx[test]])
    times = idx[test,2]
    comparisons = [(j,0) for j in range(1,len(RULES))]+[(3,1),(3,7)]
    for panel in ('extra','local'):
        mask = sets[test]==panel
        estimates(panel,loss[mask],seeds[mask],RULES,FIELDS,rows,detail,comparisons)
        for key,part in [('early',times<100),('middle',(times>=100)&(times<230)),('late',times>=230),
                         ('ahead',x[test,-1]>0),('behind',x[test,-1]<0),('unseen_id',fresh)]:
            k = mask&part
            if k.sum():
                estimates(panel+'_'+key,loss[k],seeds[k],RULES,FIELDS,rows,None,[(3,0),(3,1)])
    return rows,detail


def positions(w):
    fields = ['location_brier','location_hit','actual_mass']
    actual = list(records(TRAJ))
    maps = read(PUBLIC)
    np.testing.assert_allclose(w[:,1],[r['weights'] for r in actual],atol=1e-5)
    values,keys,counts = [],[],[]
    for r,m,probs in zip(actual,maps,w,strict=True):
        assert (r['game'],r['seed'],r['side'],r['t'])==(m['game'],m['seed'],m['side'],m['t'])
        truth = r['actual'][0]['loc']
        leaves = [a['loc'] for a in r['paths'][1]['leaves']]
        scores = []
        for p in [tactics.PRIOR,*probs]:
            totals = distribution(truth,leaves,p)
            scores.append([totals[k] for k in ('brier','hit','mass')])
        keys.append(r['seed'])
        values.append(scores)
        counts.append(len(truth))
    assert len(set(keys))==400 and sum(counts)==3695
    rows,detail = [],[]
    estimates('paths',np.array(values),keys,['static']+['past'+str(h) for h in HISTORY],fields,rows,detail,
              [(j,0) for j in range(1,5)],np.asarray(counts)[np.argsort(keys)])
    return rows,detail


def run():
    assert __debug__ and read(OUT/'protocol.json')==json.loads(json.dumps(protocol()))
    meta = {r['game']:r for r in roster()}
    with np.load(OUT/'samples.npz',allow_pickle=False) as data:
        idx,x,h,y,w = [data[k] for k in ('idx','x','h','y','w')]
    expected = [(m['game'],i,t) for m in meta.values() for i in (0,1) for t in range(30,m['turns']-5,20)]
    assert expected==list(map(tuple,idx)) and np.isfinite(x).all() and np.isfinite(h).all()
    rows,detail = teams(meta,idx,x,h,y)
    p,permap = positions(w)
    table('paired',rows+p)
    table('teams',detail)
    table('positions',permap)
    print('Complete',len(idx),'windows and 400 path checks.',sha(OUT/'samples.npz'))


if __name__=='__main__':
    run()

"""Exploratory after reading primary results. Keep recent evidence when adding older behavior."""
from score import (np,OUT,SEED,EVENTS,LABELS,N,TIE,FIELDS,roster,estimates,matches,table)
import csv

METHODS = ('recent2','recent2_older','recent2_sham','recent2_other_side')


def predict(meta,idx,x,h,ref,test,source):
    # No payoff from the test set. The fourth rule uses the observer's own older history.
    a = x[ref]
    seeds = idx[ref,0]
    norms = (a*a).sum(axis=1)
    paired = {tuple(gi):j for j,gi in enumerate(idx)}
    other = np.array([paired[g,1-i,t] for g,i,t in idx])
    recent = h[:,LABELS.index('recent2')]
    older = h[:,LABELS.index('past20_skip6')]
    rng = np.random.default_rng(SEED)
    excluded,output = {},[]
    for j in range(0,len(test),96):
        batch = test[j:j+96]
        dist = norms[None,:]-2*x[batch]@a.T
        ids = []
        for b,d in zip(batch,dist):
            g = idx[b,0]
            if g not in excluded:
                versions = set(meta[g]['versions'])
                bad = [k for k,m in meta.items() if versions.intersection(m['versions'])]
                excluded[g] = np.isin(seeds,bad)
            ids.append(matches(d,seeds,excluded[g]))
        z = np.array(ids)
        def weights(v):
            gap = v[ref[z]]-v[batch,None]
            raw = np.exp(-np.sum(gap**2,axis=-1)/8)
            return TIE/N+(1-TIE)*raw/raw.sum(axis=1,keepdims=True)
        w,u,observer = weights(recent),weights(older),weights(older[other])
        q = np.stack([w,w*u,w*rng.permuted(u,axis=1),w*observer],axis=1)
        q /= q.sum(axis=2,keepdims=True)
        output.append(q@source[z])
    return np.concatenate(output)


def run():
    with np.load(OUT/'samples.npz') as a:
        idx,x,h,y = (a[k] for k in ('idx','x','h','y'))
    meta = {m['game']:m for m in roster()}
    sets = np.array([meta[g]['split'] for g,i,t in idx])
    ref = np.flatnonzero(np.isin(sets,['public','check']))
    test = np.flatnonzero(np.isin(sets,['extra','local']))
    f = predict(meta,idx,x,h,ref,test,y[ref])
    delta = f-y[test,None]
    ev = delta[:,:,:len(EVENTS)]**2
    losses = np.concatenate((ev.mean(axis=2,keepdims=True),ev,abs(delta[:,:,len(EVENTS):])),axis=2)
    seeds = np.array([meta[g]['seed'] for g in idx[test,0]])
    rows,detail = [],[]
    for panel in ('extra','local'):
        keep = sets[test]==panel
        estimates(panel,losses[keep],seeds[keep],METHODS,FIELDS,rows,detail,
                  [(1,0),(1,2),(1,3),(3,0)])
    with (OUT/'teams.csv').open() as stream:
        prior = {int(r['seed']):r for r in csv.DictReader(stream) if r['rule']=='recent2'}
    for r in detail:
        if r['rule']=='recent2':
            before = prior[r['seed']]
            for field in FIELDS:
                assert abs(r[field]-float(before[field]))<1e-7
    table('incremental',rows)
    table('increments_by_map',detail)
    for r in rows:
        if r['metric']=='events' or (r['base']=='recent2' and r['rule']=='recent2_older'):
            print(r['panel'],r['rule'],r['base'],r['metric'],*[round(r[k],7) for k in ('delta','lo','hi')])


if __name__=='__main__':
    run()

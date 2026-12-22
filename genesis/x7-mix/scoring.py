"""Offline evaluation of the locked batch. Only forecasting receives past frames. This module sees the labels."""
from experiment import *
METHODS=['A','B','C','D','static']
UNIFORM=np.full(8,1/8)
GROUPS=('main','external','g14','x7','g6','g9','g12','without_g9','seat0','seat1')


def group(r):
    return r['panel'] if r['panel'] in ('external','g14') else 'main'


def member(r,g):
    return (g in (r['panel'],group(r)) or
            (group(r)=='main' and (g=='seat'+str(r['side']) or
                                   (g=='without_g9' and r['panel']!='g9'))))


def boot(rows):
    keys,ix=np.unique([r['seed'] for r in rows],return_inverse=True)
    n=len(keys)
    sampled=np.random.default_rng(772881).multinomial(n,np.full(n,1/n),size=3000)
    def interval(delta,divisor=None):
        delta=np.asarray(delta)
        if divisor is None:
            divisor=np.ones(len(delta))
        numerator=sampled@np.bincount(ix,weights=delta)
        denominator=sampled@np.bincount(ix,weights=divisor)
        return np.quantile(numerator[denominator>0]/denominator[denominator>0],[.025,.975])
    return n,interval


def distribution(target,draws,prob):
    assert len(draws)==len(prob)==8 and np.all(np.asarray(prob)>0)
    rows=Counter()
    for actual,samples in zip(target,zip(*draws)):
        masses=Counter()
        for s,w in zip(samples,prob):
            masses[s]+=float(w)
        # Stable tie break is the first orientation in the tied set.
        top=max(masses,key=masses.get)
        power=sum(w*w for w in masses.values())
        rows['cover']+=int(actual in masses)
        rows['hit']+=int(top==actual)
        rows['mass']+=masses[actual]
        rows['support']+=len(masses)
        rows['brier']+=1+power-2*masses[actual]
    return rows


def combo(method,w):
    if method in ('A','C'):
        return 0,UNIFORM
    return 1,PRIOR if method=='static' else np.asarray(w)


def forecast_record(r,j):
    actual=r['actual'][j]
    out=dict(panel=r.get('panel','public'),case=r.get('case',r.get('game')),seed=r['seed'],side=r['side'],
             t=r['t'],arm=j,n=len(r['ids']),live=sum(v!=-1 for v in actual['loc']))
    for key in ('A','B','static'):
        idx,p=combo(key,r['weights'])
        path=r['paths'][idx]
        leaves=path['leaves'][j*8:j*8+8]
        dist=distribution(actual['loc'],[a['loc'] for a in leaves],p)
        survivor=[k for k,v in enumerate(actual['loc']) if v!=-1]
        live=distribution([actual['loc'][k] for k in survivor],
                          [[a['loc'][k] for k in survivor] for a in leaves],p)
        moves=distribution(actual['moves'],path['moves'],p)
        for m in ('cover','hit','mass','support','brier'):
            out[key+'_'+m]=dist[m]
        for m in ('cover','hit','brier'):
            out[key+'_live_'+m]=live[m]
        out[key+'_first_hit']=moves['hit']
        out[key+'_first_brier']=moves['brier']
        metrics=np.asarray([v['metrics'] for v in leaves])
        est=p@(metrics[:,0]-metrics[:,1])
        measured=np.asarray(actual['metrics'])
        truth=measured[0]-measured[1]
        for k,name in enumerate(['cash','cargo','pressure','mark']):
            out[key+'_'+name]=abs(est[k]-truth[k])
        out[key+'_receipts']=abs(est[3]-actual['paid'][0]+actual['paid'][1])
    return out


def forecast_report(rows):
    result=[]
    for g in ('public','main','external','g14'):
        group_rows=[r for r in rows if (r['panel']=='public' if g=='public' else
                                       r['panel']!='public' and member(r,g))]
        fields=['cover','hit','brier','support','mass','live_cover','live_hit','live_brier',
                'first_hit','first_brier','cash','cargo','pressure','mark','receipts']
        maps,ci=boot(group_rows)
        for k in fields:
            def col(name):
                return np.array([z[name] for z in group_rows],dtype=float)
            d=col('live') if k.startswith('live_') else col('n') if k in fields[:10] else np.ones(len(group_rows))
            a,b,s=[col(m+'_'+k) for m in ('A','B','static')]
            lo,hi=ci(b-a,d)
            ml,mh=ci(b-s,d)
            n=int(sum(d))
            result.append(dict(panel=g,metric=k,n=n,maps=maps,A=a.sum()/n,B=b.sum()/n,static=s.sum()/n,
                       change=(b-a).sum()/n,low=lo,high=hi,vs_static=(b-s).sum()/n,adapt_low=ml,adapt_high=mh))
    return result


def predictions(roots,verify):
    file=OUT/'net14.npy'
    if verify or file.exists():
        return np.load(file)
    from model import load_model
    import torch
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    _,fn=load_model(POLICY,device)
    z=np.asarray([[l['input'] for method in r['paths'] for l in method['leaves']] for r in roots],dtype='f')
    y=fn(z.reshape(-1,2,z.shape[-1]))[:,:,FIELDS.index('net14')].astype(float)
    leaves=y.reshape(len(roots),2,2,8,2)
    assert np.isfinite(leaves).all() and not file.exists()
    np.save(file,leaves)
    write(OUT/'frozen.json',dict(device=device,weights=sha(POLICY),inference=sha(file),
          samples=sha(OUT/'windows.jsonl.gz'),pairs=sha(OUT/'forks.jsonl.gz')))
    return leaves


def decisions(roots,y):
    rows=[]
    scenarios=[]
    old=list(csv.DictReader((OLD/'paired.csv').open()))
    for j,r in enumerate(roots):
        cash=np.asarray([[v['metrics'][0][0]-v['metrics'][1][0] for v in g['leaves']]
                         for g in r['paths']]).reshape(2,2,8)
        values=cash+y[j,...,0]-y[j,...,1]
        i=r['side']
        actual=round(r['actual'][1]['margin']-r['actual'][0]['margin'],5)
        row=dict(panel=r['panel'],case=r['case'],seed=r['seed'],side=i,t=r['t'],
                 actor=r['players'][i],opponent=r['players'][1-i],mode=r['mode'],actual=actual)
        for m in METHODS:
            index,w=combo(m,r['weights'])
            scores=[rank(v,w,m in ('C','D')) for v in values[index]]
            row[m]=round(scores[1]-scores[0],6)
            row['gain_'+m]=actual if row[m]>0 else 0.
        if j<len(old):
            o=old[j]
            assert (int(o['seed']),int(o['seat']),int(o['t']))==(r['seed'],i,r['t'])
            assert abs(float(o['A'])-row['A'])<.005 and float(o['actual'])==actual
            assert (float(o['A'])>0)==(row['A']>0)
        for n,name in enumerate(MODES):
            scenarios.append(dict(panel=r['panel'],case=r['case'],seed=r['seed'],side=i,t=r['t'],
              style=name,weight=r['weights'][n],ordinary0=values[0,0,n],ordinary1=values[0,1,n],
              mixed0=values[1,0,n],mixed1=values[1,1,n]))
        rows.append(row)
    return rows,scenarios


def action_report(rows):
    table_rows=[]
    effects=[]
    for g in GROUPS:
        z=[r for r in rows if member(r,g)]
        maps,ci=boot(z)
        col=lambda k:np.array([a[k] for a in z])
        y=col('actual')
        for m in METHODS:
            v=col(m)
            gain=col('gain_'+m)
            val=gain-col('gain_A')
            lo,hi=ci(val)
            regret=np.maximum(y,0)-gain
            table_rows.append(dict(panel=g,method=m,n=len(y),maps=maps,right=int(sum(v*y>0)),wrong=int(sum(v*y<0)),
                abstain=int(sum((v==0)&(y!=0))),ties=int(sum(y==0)),switched=int(sum(v>0)),
                mean=gain.mean(),vs_A=val.mean(),low=lo,high=hi,better=int(sum(val>0)),worse=int(sum(val<0)),
                mean_regret=regret.mean(),worst_quarter_regret=-lower_tail(-regret,np.ones(len(z))/len(z)),
                large_errors=int(sum(regret>=300))))
        for name,methods in [('B-A','BA'),('C-A','CA'),('D-A','DA'),('D-B','DB'),('D-C','DC'),
                             ('B-static',['B','static']),('interaction','DBCA')]:
            sign=[1,-1] if len(methods)==2 else [1,-1,-1,1]
            diff=sum(f*col('gain_'+m) for f,m in zip(sign,methods))
            lo,hi=ci(diff)
            effects.append(dict(panel=g,effect=name,n=len(z),delta=diff.mean(),low=lo,high=hi,
                      better=int(sum(diff>0)),worse=int(sum(diff<0))))
    return table_rows,effects


def analyze():
    check()
    assert read(OUT/'protocol.json')==json.loads(json.dumps(protocol()))
    public=list(records(OUT/'windows.jsonl.gz'))
    pairs=list(records(OUT/'forks.jsonl.gz'))
    assert len(public)==len(read(OUT/'maps.json')) and len(pairs)==248
    for data,name in [(public,'maps'),(pairs,'roots')]:
        for r,m in zip(data,read(OUT/(name+'.json'))):
            assert all(r[k]==m[k] for k in ('seed','side','t'))
            assert np.isclose(sum(r['weights']),1.) and np.all(np.asarray(r['weights'])>=PRIOR*FLOOR)
            for p in r['paths']:
                assert len(p['leaves'])==8*len(r['actual'])
    y=predictions(pairs,'--verify' in sys.argv)
    meta=read(OUT/'frozen.json')
    assert meta['weights']==FROZEN and meta['inference']==sha(OUT/'net14.npy')
    assert meta['samples']==sha(OUT/'windows.jsonl.gz') and meta['pairs']==sha(OUT/'forks.jsonl.gz')
    raw_rows=[forecast_record(r,j) for r in public+pairs for j in range(len(r['actual']))]
    table('forecast_detail',raw_rows)
    table('forecast',forecast_report(raw_rows))
    table('weights',[dict(panel=r.get('panel','public'),case=r.get('case',r.get('game')),
             seed=r['seed'],side=r['side'],t=r['t'],observations=r['seen'],
             change=.5*np.abs(PRIOR-r['weights']).sum(),**dict(zip(MODES,r['weights']))) for r in public+pairs])
    decisions_table,values=decisions(pairs,y)
    table('decisions',decisions_table)
    table('scenarios',values)
    score,contrasts=action_report(decisions_table)
    table('actions',score)
    table('effects',contrasts)
    print('Verified',len(public),'public snapshots,',len(pairs),'paired starts,',y.size//2,'decision leaves.')


if __name__=='__main__':
    analyze()

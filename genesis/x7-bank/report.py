"""Compute paired errors and event differences, keeping the two replay panels separate."""
from panel import *
import csv
import io
from statistics import mean

def emit(name,rows):
    s=io.StringIO()
    w=csv.DictWriter(s,rows[0].keys(),lineterminator='\n')
    w.writeheader()
    for r in rows:
        w.writerow({k:round(float(v),5) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    path=OUT/(name+'.csv')
    if path.exists() or '--verify' in sys.argv:
        assert path.read_text()==s.getvalue()
    else:
        path.write_text(s.getvalue())

def grouped(rows,split,field='game'):
    return [x for x in rows if meta[x[field]]['split']==split]

def accuracy(rows,split):
    ids=np.unique([meta[r['game']]['seed'] for r in rows],return_inverse=True)[1]
    rng=np.random.default_rng(1222)
    n=len(set(ids))
    samples=rng.multinomial(n,np.ones(n)/n,size=2000)
    def cube(f):
        return np.asarray([r[f] for r in rows]).reshape(len(rows),len(H),4)
    press=np.array([r['press'] for r in rows])
    for r in rows:
        assert all(0<=v<=t+.001 for v,t in zip(r['safe'],r['actual']))
    def by(y,axis):
        if axis=='base':
            return y
        if axis=='pressed':
            return np.where(press,y,np.nan)
        team=y.reshape(len(y),2,2).sum(2)
        if axis=='team':
            return team
        return (team[:,0]-team[:,1])[:,None]
    results=[]
    pred={k:cube(k) if k!='zero' else np.zeros_like(cube('actual')) for k in TACTICS}
    for label in ('actual','safe'):
        data=cube(label)
        for j,h in enumerate(H):
            for axis in ('base','pressed','team','gap'):
                y=by(data[:,j],axis)
                mask=np.isfinite(y)
                orig=by(pred['intent'][:,j],axis)
                counts=np.bincount(ids,weights=mask.sum(1))
                denom=samples@counts
                for name,z in pred.items():
                    x=by(z[:,j],axis)
                    diff=(x-y)[mask]
                    r=np.corrcoef(x[mask],y[mask])[0,1] if name!='zero' and x[mask].std()>0 else None
                    wins=None
                    if axis=='gap':
                        take=abs(y)>=30
                        wins=np.mean(np.where(x[take]==0,.5,(x[take]*y[take]>0)*1.))
                    # Map-cluster paired interval for incremental route value vs intent.
                    low=high=None
                    if name=='route':
                        gain=np.nansum(abs(orig-y)-abs(x-y),axis=1)
                        boot=samples@np.bincount(ids,weights=gain)/denom
                        low,high=np.quantile(boot,[.025,.975])
                    results.append(dict(panel=split,target=label,h=h,unit=axis,method=name,
                        maps=n,N=len(diff),truth=y[mask].mean(),forecast=x[mask].mean(),
                        mae=abs(diff).mean(),bias=diff.mean(),rmse=np.sqrt((diff**2).mean()),corr=r,
                        gap_sign_if_abs_ge_30=wins,gap_n=int((abs(y)>=30).sum()) if axis=='gap' else None,
                        gain_vs_intent_low=low,gain_vs_intent_high=high))
    return results

def attribution(rows,split):
    results=[]
    for tag in ['all','heavy','heavy_near','heavy_far']:
        subset=[r for r in rows if (tag=='all' or r['value_at_least_40']) and
                (tag!='heavy_near' or r['d']<=3) and (tag!='heavy_far' or r['d']>3)]
        mass=sum(r['c'] for r in subset)
        data=np.array([r['flow'] for r in subset])
        assert abs(data.sum(2)-np.array([r['c'] for r in subset])[:,None]).max()<.0001
        for j,h in enumerate(WINDOWS):
            frac=data[:,j].sum(0)/mass
            results.append(dict(panel=split,band=tag,h=h,N=len(subset),amount=mass,
              captor_bank=frac[0],victim_bank=frac[1],captor_tree=frac[2],victim_tree=frac[3],
              ground=frac[4],on_worker=frac[5],ever_captor_paid=(data[:,j,0]>0).mean()))
    return results

def paired(rows,split):
    results=[]
    for kind,tag in [('exchange','all'),('exchange','last'),('exchange','spare'),
                     ('take','all'),('take','near_captor'),('take','far_captor')]:
        def valid(r):
            if r['kind']!=kind:
                return False
            if tag in ('last','spare'):
                return r['strata'][2]==int(tag=='spare')
            if tag!='all':
                return (r['x'][2]*2<=3)==(tag=='near_captor')
            return True
        # The capture subgroups split at pre-contact worker position, not post-contact destination.
        pairs=[p for p in rows if valid(p['event']) and valid(p['control'])]
        if not pairs:
            continue
        acts,base=[[p[k] for p in pairs] for k in ('event','control')]
        seeds=np.array([[meta[r['game']]['seed'] for r in group] for group in (acts,base)]).T
        assert np.all(seeds[:,0]!=seeds[:,1])
        a,b=[np.array([r['x'] for r in group]) for group in (acts,base)]
        balance=(a.mean(0)-b.mean(0))/np.maximum(np.sqrt((a.var(0)+b.var(0))/2),.0001)
        for j,h in enumerate(WINDOWS):
            A,B=[np.array([r['results'][j] for r in group]) for group in (acts,base)]
            changes=(A-B)
            gap=changes[:,2]-changes[:,3]
            effect={k:v for k,v in zip(LABELS,changes.mean(0))}
            # Sensitivity, not confidence intervals. Drop pairs containing each seed on either side.
            loo=[gap[(seeds!=s).all(1)].mean() for s in np.unique(seeds)]
            results.append(dict(panel=split,kind=kind,group=tag,h=h,N=len(acts),
              treated_seeds=len(set(seeds[:,0])),max_abs_smd=abs(balance).max(),
              previous_bank_gap_delta=180*(a[:,-7].mean()-b[:,-7].mean()-a[:,-2].mean()+b[:,-2].mean()),
              **effect,net_gap=gap.mean(),net_gap_median=np.median(gap),positive=(gap>0).mean(),
              loo_min=min(loo),loo_max=max(loo),event_bank=A[:,0].mean(),control_bank=B[:,0].mean(),
              event_other_bank=A[:,1].mean(),control_other_bank=B[:,1].mean(),
              event_net=A[:,2].mean(),control_net=B[:,2].mean(),event_other_net=A[:,3].mean(),control_other_net=B[:,3].mean()))
    return results

def siblings():
    """Read only the already-run paired counterfactuals. No decision calls."""
    cross=read(CROSS/'plan.json')['cases']
    rows=[json.loads(l) for l in (CROSS/'ledgers.jsonl').read_text().splitlines()]
    out=[]
    for c in cross:
        if c['test'] not in ('press','convoy'):
            continue
        base,alt=[r for r in rows if r['id']==c['id']][:2]
        unit=c['units'][0]
        hit=next(((j+1,move[unit]) for j,move in enumerate(alt['moves']) if unit in move
                  and not move[unit]['arrived'] and move[unit]['contact']),None)
        if not hit:
            continue
        when,point=hit
        for h in WINDOWS:
            u,v=alt['totals'][str(h)],base['totals'][str(h)]
            out.append(dict(id=c['id'],seed=c['seed'],seat=c['seat'],foe=c['foe'],t=c['t'],
              kind=c['test'],contact_step=when,load=point['load'],h=h,
              our_bank=u['ours']['bank']-v['ours']['bank'],their_bank=u['foe']['bank']-v['foe']['bank'],
              our_net=u['ours']['net']-v['ours']['net'],their_net=u['foe']['net']-v['foe']['net'],
              gap=u['gap']-v['gap']))
    return out

if __name__=='__main__':
    assert read(OUT/'plan.json')==json.loads(json.dumps(PLAN))
    meta=read(OUT/'games.json')
    assert all(x['game']==j for j,x in enumerate(meta))
    assert all(g['seed'] not in USED for g in meta if g['split']=='local')
    frames,pairs,tags=[list(records(OUT/(a+'.jsonl.gz'))) for a in ['forecasts','pairs','carbon']]
    assert len(frames)==sum(len(range(30,m['turns']-9,5)) for m in meta)
    assert len(pairs)==sum(r['matched'] for r in read(OUT/'opportunities.json'))
    seen=set()
    for p in pairs:
        a,b=p['event'],p['control']
        assert a['treated'] and not b['treated'] and a['strata']==b['strata'] and a['kind']==b['kind']
        assert meta[a['game']]['split']==meta[b['game']]['split']
        assert p['dist']<=3.5 and abs(math.dist(a['x'],b['x'])-p['dist'])<1.e-6
        key=(b['game'],b['t'],b['side'],b['kind'],b['unit'])
        assert key not in seen
        seen.add(key)
    scores=[]; effects=[]; funds=[]
    for split in ['public','local']:
        scores+=accuracy(grouped(frames,split),split)
        effects+=paired([p for p in pairs if meta[p['event']['game']]['split']==split],split)
        funds+=attribution(grouped(tags,split),split)
    for label,data in [('accuracy',scores),('matches',effects),('distribution',funds),('siblings',siblings())]:
        emit(label,data)
    print(len(meta),'games;',len(frames),'windows;',len(pairs),'pairs;',len(tags),'captures')

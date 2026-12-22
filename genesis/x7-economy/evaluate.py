"""Check accounting identities and report comparisons without replaying a decision."""
from cases import OUT,H,LOCK,LANES,read,records
import numpy as np
import sys
import io
import csv
from collections import Counter

def emit(name,rows):
    out=io.StringIO()
    w=csv.DictWriter(out,list(rows[0]),lineterminator='\n')
    w.writeheader()
    for row in rows:
        w.writerow({k:round(float(v),6) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    path=OUT/(name+'.csv')
    if '--verify' in sys.argv or path.exists():
        assert path.read_text()==out.getvalue(),path
    else:
        path.write_text(out.getvalue())

def check(teams):
    for r in teams:
        v,l=r['estimate'],r['truth']
        for x in (v,l):
            assert abs(x['tree']-x['gross']+x['invest'])<.00001
            assert x['deaths']>=0 and x['fresh']>=0 and x['hire']>=0
        assert abs(l['net']-l['bank']-l['tree']+l['hire'])<1.e-5
        assert abs(v['net']-v['bank']-v['fresh']-v['tree']+v['hire'])<1.e-5

def components(data,meta):
    result=[]
    for panel in ('public','local','check'):
        for h in H:
            subset=[x for x in data if x['h']==h and meta[x['game']]['split']==panel]
            for who in ('teams','margin'):
                def vector(k):
                    arr=np.array([[[r[k][f] for f in fields] for r in row['teams']] for row in subset])
                    return arr[:,0]-arr[:,1] if who=='margin' else arr.reshape(-1,len(fields))
                fields=['bank','tree','gross','invest','hire','deaths','days','fresh','live','lost','net']
                p,y,b=map(vector,['estimate','truth','simple'])
                bycol=lambda k:fields.index(k)
                for j,f in enumerate(fields):
                    # The existing-load bank estimate is evaluated against traced old cargo.
                    real=y[:,j].copy()
                    if f=='bank':
                        real-=y[:,bycol('fresh')]
                    if f=='net':
                        reference=p[:,bycol('bank')]
                    else:
                        reference=b[:,j]
                    forecast=p[:,j]
                    result.append(dict(panel=panel,h=h,unit=who,field=f,n=len(real),
                           observed=real.mean(),estimated=forecast.mean(),
                           mae=abs(forecast-real).mean(),bias=(forecast-real).mean(),
                           reference_mae=abs(reference-real).mean(),
                           zero_mae=abs(real).mean(),
                           rmse=np.sqrt(((forecast-real)**2).mean())))
                def z(k):return p[:,bycol(k)]
                ynet=y[:,bycol('net')]
                for f,forecast in [('trees',z('bank')+z('tree')),('workers',z('bank')+z('fresh')-z('hire')),
                                   ('no_fresh',z('net')-z('fresh')),('runrate',b[:,bycol('net')]),
                                   ('bank_all',z('bank')+z('fresh'))]:
                    real=ynet if f!='bank_all' else y[:,bycol('bank')]
                    result.append(dict(panel=panel,h=h,unit=who,field=f,n=len(real),
                        observed=real.mean(),estimated=forecast.mean(),mae=abs(forecast-real).mean(),
                        bias=(forecast-real).mean(),reference_mae=abs(z('bank')-real).mean(),
                        zero_mae=abs(real).mean(),rmse=np.sqrt(((forecast-real)**2).mean())))
    return result

def margin(team,k):
    return team[0][k]-team[1][k]

def summary(row):
    """Intervention minus control, from actor's seat. Values include the observed first step once."""
    start={k:margin(row['alt']['now'],k)-margin(row['base']['now'],k) for k in ['net','bank','tree','hire']}
    for a,b in zip(row['alt']['results'],row['base']['results']):
        assert a['h']==b['h']
        check(a['teams']);check(b['teams'])
        def change(k):
            return {f:margin([s[k] for s in a['teams']],f)-margin([s[k] for s in b['teams']],f)
                    for f in ['bank','tree','hire','fresh','net','deaths','days','live']}
        p,y=change('estimate'),change('truth')
        s=start['net']
        ds=dict(panel=row['panel'],case=row['case'],actor=row['players'][row['side']],
             opponent=row['players'][1-row['side']],seed=row['seed'],seat=row['side'],style=row['style'],
             t=row['t'],h=a['h'],mode=row['mode'],first=s,actual=s+y['net'],
             actual_bank=start['bank']+y['bank'],actual_tree=start['tree']+y['tree'],actual_hire=start['hire']+y['hire'],
             transport=start['bank']+p['bank'],book=s+p['bank'],
             trees=s+p['bank']+p['tree'],workers=s+p['bank']+p['fresh']-p['hire'],
             joint=s+p['net'],no_fresh=s+p['net']-p['fresh'])
        assert abs(ds['actual']-ds['actual_bank']-ds['actual_tree']+ds['actual_hire'])<.0001
        for k,v in p.items():
            ds['future_'+k]=v
            ds['true_'+k]=y[k]
        yield {k:round(x,5) if isinstance(x,float) else x for k,x in ds.items()}

def score(rows):
    result=[]
    for panel in ['x7','g6','g9','g12','legacy','forest','all']:
        for h in H:
            cohort=[r for r in rows if r['h']==h and (r['panel']==panel or panel=='all'
                      or (panel=='legacy' and r['panel']!='x7') or (panel=='forest' and r['style']=='forest'))]
            if not cohort:
                continue
            actual=np.array([r['actual'] for r in cohort])
            valid=actual!=0
            clear=abs(actual)>=30
            ix=np.unique([r['seed'] for r in cohort],return_inverse=True)[1]
            n=ix.max()+1
            samples=np.random.default_rng(5211).multinomial(n,np.ones(n)/n,size=2000)
            def ci(v):
                bounds=np.quantile((samples@np.bincount(ix,weights=v))/(samples@np.bincount(ix)),[.025,.975])
                return tuple(bounds)
            reference=np.array([r['book'] for r in cohort])
            for field in LOCK['variants']:
                pred=np.array([r[field] for r in cohort])
                right=pred*actual>0
                worse=pred*actual<0
                err=abs(pred-actual)
                # Willing to keep original when tied. Compare to taking original everywhere.
                chosen=(pred>0)
                gain=actual*chosen
                low,high=ci(abs(reference-actual)-err)
                hit_low,hit_high=ci(right.astype(float)-(reference*actual>0))
                result.append(dict(panel=panel,h=h,method=field,n=len(cohort),maps=n,
                    different=int(valid.sum()),right=int(right.sum()),wrong=int(worse.sum()),
                    abstain=int(((pred==0)&valid).sum()),large=int(clear.sum()),large_right=int(right[clear].sum()),
                    mae=err.mean(),mae_gain_from_book=(abs(reference-actual)-err).mean(),low=low,high=high,
                    hit_gain_low=hit_low,hit_gain_high=hit_high,alternate=int(chosen.sum()),
                    mean_gain_vs_original=gain.mean(),mean_regret=(np.maximum(actual,0)-gain).mean()))
    return result

if __name__=='__main__':
    assert read(OUT/'design.json')==LOCK
    games=read(OUT/'sources.json')
    meta={g['game']:g for g in games}
    data=list(records(OUT/'estimates.jsonl.gz'))
    assert len(meta)==len(games)==707
    assert len(data)==sum(3*len(range(30,g['turns']-9,10)) for g in games)
    for v in data:
        check(v['teams'])
    pairs=list(records(OUT/'pairs.jsonl.gz'))
    assert Counter(p['panel'] for p in pairs)==dict(x7=18,g6=88,g9=86,g12=22)
    rows=[r for p in pairs for r in summary(p)]
    assert sum(r['h']==5 for r in rows)==214
    prior={(int(r['case']),int(r['pred_steps'])):r for r in csv.DictReader((LANES/'branch_ranks.csv').open())
           if r['group']=='primary'}
    for r in rows:
        if r['panel']=='x7':
            old=prior[r['case'],r['h']]
            for field,ref in [('transport','final'),('actual','cash'),('actual_bank','bank'),
                              ('actual_tree','trees'),('actual_hire','hire')]:
                assert abs(r[field]-float(old[ref]))<.0001
    emit('components',components(data,meta))
    emit('paired',rows)
    emit('summary',score(rows))
    print(len(data)//3,'positions;',len(rows),'paired horizons; prior accounting and predictions verified')

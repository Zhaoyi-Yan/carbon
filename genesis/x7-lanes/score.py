"""Report the locked batch. Recalculate all comparisons from archived predictions only."""
from batch import OUT,H,NAMES,FLAGS,records,read
import csv
import io
import sys
import numpy as np

def emit(stem,rows):
    buf=io.StringIO()
    wt=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    wt.writeheader()
    for row in rows:
        wt.writerow({k:round(float(v),6) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    path=OUT/(stem+'.csv')
    if path.exists() or '--verify' in sys.argv:
        assert path.read_text()==buf.getvalue(),path
    else:
        path.write_text(buf.getvalue())

def avg(x):
    return np.mean(x) if len(x) else None

def metrics(x,y):
    z=y==0
    big=y>=100
    actual_positive=y>0
    return dict(n=len(y),truth=avg(y),pred=avg(x),bias=avg(x-y),mae=avg(abs(x-y)),
                rmse=np.sqrt(avg((x-y)**2)),zero_n=int(z.sum()),zero_pred=avg(x[z]),
                zero_fp50=avg(x[z]>=50),positive_mae=avg(abs(x-y)[actual_positive]),
                big_n=int(big.sum()),big_mae=avg(abs(x-y)[big]),big_recall50=avg(x[big]>=50),
                big_under=avg(np.maximum(y-x,0)[big]))

def score(panel,rows,meta):
    idx=np.unique([meta[r['game']]['seed'] for r in rows],return_inverse=True)[1]
    count=idx.max()+1
    draws=np.random.default_rng(7331).multinomial(count,np.ones(count)/count,size=2000)
    def matrix(key):
        return np.array([r[key] for r in rows]).reshape(-1,len(H),4)
    flags=np.array([r['flags'] for r in rows])
    masks={name:(flags&(1<<j))!=0 for j,name in enumerate(FLAGS)}
    press=masks['pressed']
    trade=np.array([r['was_trade'] for r in rows])
    assert (masks['recent']|~trade).all()
    base={'all':np.ones_like(press),'pressed':press,'clear':~press}
    groups={'direct':masks['direct']&press,'no_direct':~masks['direct']&press,
        'multiple':masks['multiple'],'pair':masks['pair'],'stalled':masks['stalled']&press,
        'persistent':masks['persistent'],'new':press&~masks['persistent'],
        'recent':masks['recent'],'confirmed':trade,
        'cleared':trade&~press,'marked':masks['marked'],'marked_pressed':masks['marked']&press}
    for m in ('persistent','multiple','pair'):
        assert not (masks[m]&~press).any()
    cube={k:matrix(k) for k in NAMES+('truth','safe')}
    cube['zero']=np.zeros_like(cube['truth'])
    rows_out=[];diff=[];direction=[];checks=[]
    for k,h in enumerate(H):
        for target in ('truth','safe'):
            y=cube[target][:,k]
            for group,mask in {**base,**(groups if h==5 else {})}.items():
                if not mask.any():
                    continue
                y1=y[mask]
                data={name:cube[name][:,k][mask] for name in ('zero',*NAMES)}
                table={key:metrics(x,y1) for key,x in data.items()}
                info=dict(panel=panel,h=h,target=target,group=group)
                for name,x in data.items():
                    rows_out.append(dict(**info,method=name,**table[name]))
                if group=='pressed' and target=='truth' and h==5:
                    for name in NAMES[2:]:
                        v=table[name]
                        checks.append(dict(panel=panel,method=name,
                            mae_pass=int(v['mae']<min(table[key]['mae'] for key in ['old','half','zero'])),
                            bias_pass=int(abs(v['bias'])<=10),
                            big_pass=int(v['big_mae']<=table['old']['big_mae']+10),
                            overall_pass=int(avg(abs(cube[name][:,k]-y))<=avg(abs(cube['old'][:,k]-y)))))
                if target=='truth' and h==5:
                    compare=[('lane','old'),('combined','old'),('combined','half'),('combined','zero'),
                             ('combined','exchange'),('combined','cargo'),('combined','lane')]
                    idm=np.repeat(idx,4)[mask.ravel()]
                    weights=np.bincount(idm,minlength=count)
                    denom=draws@weights
                    for a,b in compare:
                        gain=abs(data[b]-y1)-abs(data[a]-y1)
                        v=draws@np.bincount(idm,weights=gain,minlength=count)
                        lo,hi=np.quantile(v[denom>0]/denom[denom>0],[.025,.975])
                        diff.append(dict(**info,a=a,b=b,n=mask.sum(),maps=int((weights>0).sum()),
                                         mae_gain=avg(gain),low=lo,high=hi))
            for group,which in [('all',np.ones(len(rows),bool)),('any_pressure',press.any(1))]:
                truth=y[which].reshape(-1,2,2).sum(2)
                dy=truth[:,0]-truth[:,1]
                for name in NAMES:
                    pred=cube[name][which,k].reshape(-1,2,2).sum(2)
                    dx=pred[:,0]-pred[:,1]
                    take=abs(dx)>=30
                    direction.append(dict(panel=panel,h=h,target=target,group=group,method=name,
                        n=len(dx),mean_team_error=avg(abs(pred-truth)),gap_mae=avg(abs(dx-dy)),
                        coverage=avg(take),correct=avg(dx[take]*dy[take]>0),ties=avg(dy[take]==0)))
    summary=dict(panel=panel,n_games=len({r['game'] for r in rows}),maps=count,windows=len(rows),
                 inferred=int(masks['recent'].sum()),actual=int(trade.sum()),paired=int(masks['pair'].sum()))
    return rows_out,diff,direction,checks,summary

def cargo(panel,marks):
    vals=np.array([m[4:] for m in marks])
    inferred,real,untreated,adjusted,paid=vals.T
    assert (paid<=real+.00002).all()
    active=inferred>0
    return dict(panel=panel,instances=len(vals),detected=active.sum(),true_n=(real>0).sum(),
        precision=((real>0)&active).sum()/active.sum(),recall=((real>0)&active).sum()/(real>0).sum(),
        recovered_amount=np.minimum(inferred,real).sum()/real.sum(),inferred_excess=np.maximum(inferred-real,0).sum(),
        target=avg(paid[active]),before=avg(untreated[active]),after=avg(adjusted[active]),
        old_mae=avg(abs(untreated-paid)[active]),adjusted_mae=avg(abs(adjusted-paid)[active]))

if __name__=='__main__':
    games=read(OUT/'games.json')
    frames=list(records(OUT/'panel.jsonl.gz'))
    marks=list(records(OUT/'marks.jsonl.gz'))
    reports={k:[] for k in ['errors','paired','direction','criteria','events','loot']}
    for name in ('public','local','extra'):
        panel=[r for r in frames if games[r['game']]['split']==name]
        result=score(name,panel,games)
        for file,v in zip(reports,result[:4]):
            reports[file].extend(v)
        reports['events'].append(result[-1])
        reports['loot'].append(cargo(name,[m for m in marks if games[m[0]]['split']==name]))
    for k,rows in reports.items():
        emit(k,rows)
    print('Verified',len(frames),'windows and',len(marks),'carrier observations.')

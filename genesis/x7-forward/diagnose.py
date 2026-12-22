"""Post-hoc upper-information comparison. Real +6 observations remain outside the forecasting API."""
from samples import FIELDS, inputs_for_value
from source import *
sys.path.insert(0,str(ROOT))
from score import interval


def raw(job):
    m,prefix,arms = job
    i,t = m['side'],m['t']
    xs = []
    for arm in arms:
        b = playlog(m['seed'],prefix+arm[:6])
        income = {u:z[1] for u,z in b.paid[-1].items()}
        xs.append(inputs_for_value(b.frames[t:t+7],income,t+6)[[i,1-i]])
    return np.stack(xs)


def extract():
    from model import load_model
    path = OUT/'value.npz'
    assert sha(path)==read(OUT/'fit.json')['weights']
    jobs = list(rows_for_forks())
    with ProcessPoolExecutor(4) as pool:
        x = np.stack(list(pool.map(raw,jobs,chunksize=3)))
    assert len(x)==190
    _,pred = load_model(path,'mps')
    score = pred(x.reshape(-1,2,x.shape[-1])).reshape(len(jobs),2,2,-1)
    with (OUT/'transfer_pairs.csv').open() as f:
        rows = list(csv.DictReader(f))
    out = []
    for k,((m,*_),r) in enumerate(zip(jobs,rows)):
        assert m['panel']==r['panel'] and m['case']==int(r['case']) and m['seed']==int(r['seed'])
        primary = score[k,:,:,FIELDS.index('net14')].astype(float)
        diff = primary[1] - primary[0]
        out.append(dict(panel=m['panel'],case=m['case'],seed=m['seed'],seat=m['side'],
                        real6_net14=diff[0]-diff[1]))
    csvout('observed_leaves',out)


def compare():
    def load(file):
        with (OUT/(file+'.csv')).open() as f:
            return list(csv.DictReader(f))
    rows = load('transfer_pairs')
    actual = load('observed_leaves')
    assert len(rows)==len(actual)==190
    for r,a in zip(rows,actual):
        assert all(r[k]==a[k] for k in ['panel','case','seed','seat'])
        r['real6_net14']=a['real6_net14']
    reports = []
    for panel in ('all','x7','g6','g9','g12','without_g9'):
        subset = [r for r in rows if panel in ('all',r['panel']) or panel=='without_g9' and r['panel']!='g9']
        def col(k):
            return np.array([float(r[k]) for r in subset])
        y, real, pred = col('after20'),col('realized_cash'),col('cash6')
        cases = {'sim_cash':pred,'sim_bank':col('forward'),'sim_value':col('nn_net14'),
                 'real_cash':real,'real_bank':col('hindsight'),'real_value':real+col('real6_net14')}
        for method,v in cases.items():
            ref = cases[method.split('_')[0]+'_bank']
            gain = y*(v>0)
            change = gain - y*(ref>0)
            lo,hi = interval(change,col('seed'))
            reports.append(dict(panel=panel,method=method,n=len(y),right=int(sum(v*y>0)),
                wrong=int(sum(v*y<0)),abstain=int(sum((v==0)&(y!=0))),gain=gain.mean(),
                versus_bank=change.mean(),improved=int(sum(change>0)),worse=int(sum(change<0)),
                low=lo,high=hi,mae=np.abs(v-y).mean()))
    csvout('information',reports)


if __name__=='__main__':
    if '--verify' not in sys.argv:
        extract()
    compare()

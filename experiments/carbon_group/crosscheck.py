"""3-fold follow-up. Aggregate disjoint out-of-fold maps, not game-level p values."""
import csv
import json
import numpy as np
from evaluate import ROOT, T, N, METHODS, train, read_table

def folds(table,method,lr):
    results=[]
    for k in range(3):
        mask=np.arange(24)%3==k
        tr,ev=table[~mask],table[mask]
        reward=tr[:,:,:,0].mean((0,1))
        baseline=reward.mean()
        best=reward.max()
        if best-baseline<1.e-9:
            raise ValueError('No distinction between training arms')
        if method=='uniform':
            policy=np.full((N,T+1,4),.25)
        elif method=='greedy':
            policy=np.tile(np.eye(4)[reward.argmax()],(N,T+1,1))
        else:
            policy,_=train(tr,method,lr)
        u=policy@reward
        gap=(u-baseline)/(best-baseline)
        hit=gap>=.5
        hits=(hit.cumsum(1)>0).sum(0).tolist()
        y=np.einsum('na,mac->nmc',policy[:,-1],ev.mean(axis=1))
        results.append(dict(fold=k,train_baseline=float(baseline),train_best=float(best),
            training_best_arm=int(reward.argmax()),goal=float(.5*(baseline+best)),
            hit_counts=None if method in ('uniform','greedy') else hits,
            progress=float(gap[:,-1].mean()), train_final=float(u[:,-1].mean()),
            heldout=y.mean((0,1)).tolist(),maps=np.flatnonzero(mask).tolist(),
            per_map=y.mean(0).tolist(),p=policy[:,-1].mean(0).tolist()))
    return results

def main():
    d=read_table(ROOT/'equal96.jsonl',{'equal96':24})['equal96']
    rows=[json.loads(t) for t in (ROOT/'equal96.jsonl').read_text().splitlines()]
    assert all(r['learner_channels']==r['rival_channels']==96 for r in rows)
    prev={json.loads(t)['layout'] for path in ['games.jsonl','panel96.jsonl']
          for t in (ROOT/path).read_text().splitlines()}
    assert len(prev)==68 and not prev.intersection(r['layout'] for r in rows)
    assert np.allclose(d[:,0,0,0],-d[:,1,0,0])
    result={}
    stats=[]
    for lr in [.1,.3,1.]:
        for m in ('uniform','greedy','win8')+METHODS:
            r=folds(d,m,lr)
            result[f'{lr}/{m}']=r
            val=np.mean([t['heldout'] for t in r],axis=0)
            hits=[t['hit_counts'][-1] if t['hit_counts'] else None for t in r]
            prog=np.mean([t['progress'] for t in r])
            train_u=np.mean([t['train_final'] for t in r])
            stats.append([lr,m,*hits,prog,train_u,*val])
            if lr==.3:print(m,hits,round(prog,3),round(train_u,4),np.round(val,4))
    (ROOT/'folds.json').write_text(json.dumps(result,indent=2)+'\n')
    with (ROOT/'matched.csv').open('w',newline='') as file:
        f=csv.writer(file,lineterminator='\n')
        f.writerow(['lr','method','fold0_hits','fold1_hits','fold2_hits','train_progress',
                    'train_U','out_of_fold_U','out_of_fold_win','out_of_fold_margin'])
        f.writerows(stats)
if __name__=='__main__':main()

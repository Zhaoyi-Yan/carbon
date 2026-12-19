"""Fit paired residual values from real teacher trajectories and audit every transition."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
from common import HERE, benchmark, runtime, history
from branches import LOG, HORIZON, selected_turns, step, idgen
import numpy as np

DEPTHS=(1,3,5,7,9)


def branch(v,st,env,ids,track,side,log):
    idgen.reset()
    idgen._id_dict.update(ids)
    sim=deepcopy(st)
    h=deepcopy(track)
    boards={}
    for d,(actions,cash) in enumerate(log['steps'],1):
        for s in (0,1):
            benchmark.validate_actions(actions[s],sim[0].observation.players[s])
        assert step(sim,env,actions)==cash
        view=benchmark.observe(sim,side,sim[0].observation.step)
        bel,known=h.update(view)
        if d in DEPTHS or d==len(log['steps']):
            boards[d]=(v.SimState.from_obs(view,bel),list(known))
    last=boards[len(log['steps'])][0]
    diff=last.cash[side]-last.cash[1-side]
    # Train for actual cash plus a discounted liquidation value at truncation.
    # Real deposits are never replaced with a downstream value estimate.
    label=diff+.65*(v._economic(last,side,env.configuration)-diff)
    return boards,diff,label


def collect(v,episodes):
    games=[json.loads(raw) for raw in gzip.open(LOG)]
    assert len(games)==len(episodes)
    layouts=sorted({g['layout'] for g in episodes})
    assert len(layouts)==20
    samples=[]
    horizon_calls=0
    n_transitions=0
    n_roots=0
    for g,item in zip(games,episodes):
        ticks,side=selected_turns(g)
        assert (item['seat'],item['attempted'],item['seed'],item['layout'])==(side,ticks,g['seed'],g['layout_sha256'])
        st,env=benchmark.new_game(g['seed'],300)
        group=layouts.index(item['layout'])
        split='train' if group<14 else ('valid' if group<17 else 'test')
        tracker,_=history(v,st[0].observation.players,side)
        roots={r['turn']:r for r in item['roots']}
        for t,(actions,expected) in enumerate(g['actions_and_post_cash']):
            tracker.update(benchmark.observe(st,side,t))
            if t in roots:
                n_roots+=1
                r=roots[t]
                aa,bb=[b['steps'][0][0] for b in r['branches']]
                assert aa[side]!=bb[side] and aa[1-side]==bb[1-side]
                ids=dict(idgen._id_dict)
                pair=[branch(v,st,env,ids,tracker,side,b) for b in r['branches']]
                idgen.reset()
                idgen._id_dict.update(ids)
                n_transitions+=sum(len(b['steps']) for b in r['branches'])
                horizon_calls+=sum(2*(len(b['steps'])-1) for b in r['branches'])
                for depth in DEPTHS:
                    if not all(depth in p[0] for p in pair):
                        continue
                    nodes=[p[0][depth] for p in pair]
                    planes=np.concatenate([v._batch([b],known,env.configuration)[1] for b,known in nodes])
                    _,_,val=v._G4.forward_batch(planes)
                    _,base,x=v._g4_features([b for b,_ in nodes],side,env.configuration,val)
                    samples.append(dict(seed=item['seed'],seat=side,step=t,depth=depth,
                        split=split,layout=item['layout'],cash=pair[1][1]-pair[0][1],
                        target=pair[1][2]-pair[0][2],base=base[1]-base[0],
                        x=(x[1]-x[0]).tolist()))
            if t==max(ticks):
                break
            assert step(st,env,actions)==expected
    return samples,dict(roots=n_roots,transitions=n_transitions,continuation_agent_calls=horizon_calls)


def arrays(rows):
    return (np.array([r['x'] for r in rows]),np.array([r['base'] for r in rows]),
            np.array([r['target'] for r in rows]),np.array([r['cash'] for r in rows]))


def fit(rows,penalty):
    x,base,y,_=arrays(rows)
    # Limit the influence of outliers and highly correlated late observations.
    w=np.ones(len(x))
    for _ in range(5):
        a=x.T*w
        coef=np.linalg.solve(a@x+penalty*np.eye(x.shape[1]),a@(y-base))
        w=np.minimum(1.,90/(np.abs(y-base-x@coef)+.01))
    return coef


def metrics(rows,coef):
    x,base,y,cash=arrays(rows)
    pred=base+x@coef
    def mae(x):
        return float(np.mean(np.abs(x)))
    return dict(n=len(rows),maps=len({r['layout'] for r in rows}),base_mae=mae(base-y),
                fitted_mae=mae(pred-y),base_cash_mae=mae(base-cash),fitted_cash_mae=mae(pred-cash),
                v2_mae=mae(base+x[:,1]-y),sign=float(np.mean(np.sign(pred)==np.sign(y))))


def main(out,baseline):
    teacher=runtime(baseline)
    for f in ('network.py','value.py'):
        exec((HERE/f).read_text(),teacher.__dict__)
    teacher._G4=teacher._G4Network((out/'network.xz').read_bytes())
    records=[json.loads(b) for b in gzip.open(out/'v2-forks.jsonl.gz')]
    rows,report=collect(teacher,records)
    tr,va,te=([r for r in rows if r['split']==s] for s in ('train','valid','test'))
    # Conservative shrinkage, selected exclusively on disjoint validation maps.
    penalties=[2e5,1e6,5e6,2e7]
    report['validation']=[dict(ridge=p,**metrics(va,fit(tr,p))) for p in penalties]
    best=min(report['validation'],key=lambda m:m['fitted_mae'])['ridge']
    coef=fit(tr,best)
    report.update(coef=coef.tolist(),ridge=best,train=metrics(tr,coef),test=metrics(te,coef),
                  test_first=metrics([r for r in te if r['depth']==1],coef),
                  counts={s:sum(r['depth']==1 and r['split']==s for r in rows) for s in ('train','valid','test')})
    (out/'calibration.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'features.jsonl.gz').write_bytes(gzip.compress(''.join(json.dumps(r)+'\n' for r in rows).encode(),mtime=0))
    print(report['roots'],report['counts'],report['test'])


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])

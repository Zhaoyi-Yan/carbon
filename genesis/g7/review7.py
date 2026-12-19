"""Preserve both seats together for uncertainty and per-period cash accounting."""
from common7 import *
from collections import Counter
import numpy as np


def breakdown(rows):
    result={}
    for start,end in ((0,100),(100,250),(250,299),(0,299)):
        data=[]
        for r in rows:
            steps=r['checkpoints']
            delta=Counter(steps[str(end)])
            if start:
                delta.subtract(steps[str(start)])
            data.append(delta)
        fields=['margin','bank','hiring','trees_net','lost_load']
        result[f'{start}-{end}']={k:round(float(np.mean([r[k] for r in data])),2) for k in fields}
    return result


def review(out):
    d=json.loads((out/'results.json').read_text())
    rows=[r for r in d['rows'] if r['counted']]
    pairs=np.array([x[1:] for x in d['pairs']])
    assert len(pairs)==20 and len(rows)==40
    samples=pairs[np.random.default_rng(681504).integers(0,len(pairs),(50000,len(pairs)))]
    def interval(a):
        return np.round(np.quantile(a.mean((1,2)),[.025,.975]),4).tolist()
    summary=dict(map_ci95=dict(margin=interval(samples),wins=interval(samples>0)),
                 median_margin=float(np.median(pairs)),both_wins=int((pairs>0).all(1).sum()),
                 both_losses=int((pairs<0).all(1).sum()),same_map=breakdown(rows),
                 seats=[breakdown([r for r in rows if r['seat']==s]) for s in (0,1)])
    # Post-hoc sensitivity only. Keep every map in the official estimate.
    ranked=sorted(d['pairs'],key=lambda p:-(p[1]+p[2]))
    summary['sensitivity']=[]
    for n in (1,2):
        top=[p[0] for p in ranked[:n]]
        subset=[r for r in rows if r['seed'] not in top]
        summary['sensitivity'].append(dict(omit=top,all=breakdown(subset),
                seats=[breakdown([r for r in subset if r['seat']==s]) for s in (0,1)]))
    defeats={p[0] for p in d['pairs'] if max(p[1:])<0}
    summary['lost_twice']={str(seed):breakdown([r for r in rows if r['seed']==seed])
                           for seed in sorted(defeats)}
    return summary


if __name__=='__main__':
    folder=Path(sys.argv[1])
    data=review(folder)
    if '--verify' in sys.argv:
        assert json.loads((folder/'review.json').read_text())==data
    else:
        write(folder/'review.json',data)
    print(data)

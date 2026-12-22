"""Exploratory diagnostics on the completed panel only. No fitting or new rollouts."""
import csv
import gzip
import itertools
import json
from statistics import mean
from evaluate import table, OUT, NAMES, PANEL, BLIND

FAMILIES = (('Tingchao',), ('G4','G6'), ('Seaborgium',), (BLIND,))


def main():
    with (OUT/'paired.csv').open() as f:
        data = list(csv.DictReader(f))
    with gzip.open(OUT/'branches.jsonl.gz','rt') as f:
        paths = {(r['id'],r['name'],r['arm']):r['steps'] for r in map(json.loads,f)}
    last = [r for r in data if int(r['step'])==20]
    by = {(r['id'],r['step']):r for r in data}
    rotated = []
    for n in NAMES:
        for h in ('6','10','20'):
            ds = [float(x[n]) for x in last]
            guesses = []
            for x in last:
                obs = by[x['id'],h]
                guesses.append(mean(mean(float(obs[k]) for k in fam)
                                    for fam in FAMILIES if n not in fam))
            rotated.append(dict(test=n,predictor_step=int(h),target_step=20,
                                positives=sum(d>0 for d in ds),all_alt=mean(ds),
                                panel_picks=sum(q>0 for q in guesses),
                                hits=sum((q>0)==(d>0) for q,d in zip(guesses,ds)),
                                gain=mean(d if q>0 else 0 for q,d in zip(guesses,ds))))
    table('rotated',rotated)
    for r in rotated:
        if r['predictor_step']==20 or r['test']==BLIND:
            print(r['test'],r['predictor_step'],r['positives'],round(r['all_alt'],2),
                  r['panel_picks'],r['hits'],round(r['gain'],2))
    pairs = []
    for x in last:
        idx,seat = int(x['id']),int(x['seat'])
        for a,b in itertools.combinations(NAMES,2):
            turns = []
            for arm in (0,1):
                left,right = (paths[idx,n,arm] for n in (a,b))
                first = next((j for j,(p,q) in enumerate(zip(left,right)) if p[0][1-seat]!=q[0][1-seat]),20)
                assert all(p==q for p,q in zip(left[:first],right[:first]))
                if first<20:
                    assert left[first][0][seat]==right[first][0][seat]
                turns.append(first)
            assert (turns[0]==0)==(turns[1]==0)
            p,q = float(x[a]),float(x[b])
            pairs.append(dict(id=idx,a=a,b=b,common_original=turns[0],common_alt=turns[1],
                              same_first=int(turns[0]>0),delta_a=p,delta_b=q,
                              flip=int(p*q<0),strong_flip=int(min(p,q)<=-60 and max(p,q)>=60)))
    table('divergence',pairs)
    for first in (1,0):
        sub = [x for x in pairs if x['same_first']==first and BLIND not in (x['a'],x['b'])]
        print('same first',first,'pairs',len(sub),'flip',sum(x['flip'] for x in sub),
              'strong',sum(x['strong_flip'] for x in sub),
              'roots with flip',len({x['id'] for x in sub if x['flip']}))
    print('Only four',sum(min(float(x[k]) for k in PANEL)<0<max(float(x[k]) for k in PANEL) for x in last))
    print('G4/G6',[(x['id'],x['common_original'],x['common_alt']) for x in pairs if
                   (x['a'],x['b'])==('G4','G6') and x['flip']])
    print('sign changes between 6 and 20',sum((float(x['panel'])>0)!=(float(by[x['id'],'6']['panel'])>0)
                                                for x in last))


if __name__=='__main__':
    main()

"""Only run after the complete schedule has been collected. Keep failures and both seats."""
from panel import *
from collections import defaultdict
from statistics import mean
import numpy as np


def audit_one(job):
    g,k,sha,other=job
    row=audit((g,sha,other))
    assert (row['seed'],row['seat'])==k[2:]
    return row


def delta(a,b):
    # One row per matched seat and opponent. Resample whole maps, keeping styles together.
    common=[k for k in a if k in b and a[k]['counted'] and b[k]['counted']]
    if not common:return dict(n=0)
    def metrics(r):
        checkpoints={int(k):v for k,v in r['checkpoints'].items()}
        return np.array([float(r['win'])+.5*r['draw'],r['margin'],checkpoints[299]['bank'],
                         checkpoints[299]['trees_net'],checkpoints[100]['margin'],
                         checkpoints[250]['margin']-checkpoints[100]['margin'],
                         r['margin']-checkpoints[250]['margin']],float)
    by=defaultdict(list)
    for k in common:by[k[1]].append(metrics(a[k])-metrics(b[k]))
    arr=np.stack([np.r_[np.sum(x,axis=0),len(x)] for x in by.values()])
    choices=np.random.default_rng(9152131).integers(0,len(by),(30000,len(by)))
    sampled=arr[choices].sum(axis=1)
    estimates=sampled[:,:-1]/sampled[:,[-1]]
    result=dict(n=len(common),maps=len(by),better_maps=int((arr[:,1]>0).sum()),
        worse_maps=int((arr[:,1]<0).sum()),pairs_up=sum(a[k]['win'] and not b[k]['win'] for k in common),
        pairs_down=sum(b[k]['win'] and not a[k]['win'] for k in common))
    for i,name in enumerate(('points','margin','bank','trees_net','early','middle','late')):
        result[name]=dict(mean=round(float(arr[:,i].sum()/len(common)),5),
          ci95=np.round(np.quantile(estimates[:,i],[.025,.975]),5).tolist())
    return result


def summarize(rows):
    group=arena11.summarize(rows)
    s=group['summary']
    s['direct_gate']=s.pop('stable') if len(rows)==40 else None
    if 'stable' in s:del s['stable']
    return group


def compare(groups):
    data={}
    for hero in ('G4',*ARCH):
        data[hero]={(opp,r['seed'],r['seat']):r for opp in groups[hero] for r in groups[hero][opp]['rows']}
    out={}
    for hero,baseline in [('X1','G4'),('X2','G4'),('X3','G4'),('X2','X1'),('X3','X2')]:
        table={}
        for opp in ('public',*RIVALS,'G4'):
            if baseline=='G4' and opp=='G4':continue
            keep={k:r for k,r in data[hero].items() if k[0]==opp or (opp=='public' and k[0] in RIVALS)}
            table[opp]=delta(keep,data[baseline])
        out[hero+'-'+baseline]=table
    return out


def report(out):
    panel=read(out/'panel.json')
    assert panel['gate']==BAR and panel['seeds']==SEEDS and panel['public_maps']==SEEDS[:12]
    assert panel['baseline']==dict(sha256=G4,tag=TAG,commit=REV) and panel['layouts']==fresh(out)
    assert panel['training']==digest(out/'training-plan.json')
    assert panel['counts']==list(map(len,keys()))
    for k,(pid,sha) in RIVALS.items():
        assert panel['public'][k]['sha256']==sha and panel['public'][k]['id']==pid
    spec=read(out/'schedule.json')
    assert spec==dict(**panel,candidates={k:read(out/k/'delivery.json') for k in ARCH})
    for k in ARCH:
        assert read(out/k/'memory.json')['sha256']==spec['candidates'][k]['sha256']
    work=sum(keys(),[])
    with gzip.open(out/'actions.jsonl.gz') as stream:logs=[json.loads(line) for line in stream]
    assert len(logs)==len(work)==408
    jobs=[]
    for key,g in zip(work,logs,strict=True):
        checked(g,key,spec)
        hero,opp,_,side=key
        jobs.append((g,key,g['players'][side]['sha256'],g['players'][1-side]['sha256']))
    table=defaultdict(lambda:defaultdict(list))
    with ProcessPoolExecutor(6) as workers:
        for key,r in zip(work,workers.map(audit_one,jobs),strict=True):
            table[key[0]][key[1]].append(r)
    groups={a:{b:summarize(rs) for b,rs in bes.items()} for a,bes in table.items()}
    comparisons=compare(groups)
    scoreboard={}
    for hero in ('G4',*ARCH):
        s=[groups[hero][opp]['summary'] for opp in RIVALS]
        games=[r for opp in RIVALS for r in groups[hero][opp]['rows'] if r['counted']]
        result=dict(n=len(games),wins=sum(r['win'] for r in games),draws=sum(r['draw'] for r in games),
             margin=round(mean(r['margin'] for r in games),3) if games else None,
             minimum_wins=min(x['paired']['wins'] for x in s))
        if hero!='G4':
            gain=comparisons[hero+'-G4']['public']
            result['qualifies']=bool(groups[hero]['G4']['summary']['direct_gate'] and
                all(t['paired']['n']==24 and t['paired']['wins']>12 and t['paired']['mean']>0
                    and not t['times'][0]['slow'] for t in s)
                and gain['n']==72 and gain['points']['mean']>=0 and gain['margin']['mean']>0)
        scoreboard[hero]=result
    brief={k:{o:x['summary'] for o,x in v.items()} for k,v in groups.items()}
    return groups,dict(scoreboard=scoreboard,opponents=brief,comparisons=comparisons,
                       raw=digest(out/'actions.jsonl.gz'),schedule=digest(out/'schedule.json'))


if __name__=='__main__':
    out=Path(sys.argv[1])
    groups,summary=report(out)
    for f,data in [('results.json',groups),('review.json',summary)]:
        if '--verify' in sys.argv:assert read(out/f)==json.loads(json.dumps(data))
        else:locked(out/f,data)
    print('408 records verified.',summary['scoreboard'])

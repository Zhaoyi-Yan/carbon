"""Train a paired rollout ranker on G4 controls and local and hosted losses."""
from collections import Counter,defaultdict
from copy import deepcopy
import gzip
import numpy as np
from common6 import *
from forks6 import records, reset, schedule, observed, step, save
from official import turns


def readlogs(path):
    return [json.loads(b) for b in gzip.open(path)]


def partitions(games):
    result={}
    # Keep both seats and every branch on the same side of each split.
    for source,group in games.items():
        labels=sorted({g['layout_sha256'] for g in group})
        defeats={g['layout_sha256'] for g in group if g['winner']!=g['side']}
        for target in (False,True):
            layouts=[k for k in labels if (k in defeats)==target]
            n=2 if source=='online' or not target else 1
            for i,k in enumerate(layouts):
                assert k not in result
                result[k]='test' if i<n else 'valid' if i<2*n else 'train'
    return result


def label(v,st,env,ids,tracker,side,branch):
    # Actual continuation rewards never enter the rollout input.
    idgen.reset()
    idgen._id_dict.update(ids)
    clone=deepcopy(st)
    tr=deepcopy(tracker)
    realized=[]
    for acts,cash in branch['steps']:
        for i,cmd in enumerate(acts):
            benchmark.validate_actions(cmd,clone[0].observation.players[i])
        assert step(clone,env,acts)==cash
        view=benchmark.observe(clone,side,clone[0].observation.step)
        belief,_=tr.update(view)
        realized.append(cash[side]-cash[1-side])
    assert len(realized)==20 or any(p.status!='ACTIVE' for p in clone)
    final=v.SimState.from_obs(view,belief)
    last=realized[-1]
    settled=last if final.step>=299 else last+.65*(v._economic(final,side,env.configuration)-last)
    return np.array([realized[min(len(realized),10)-1],last,settled])


def features(v,states,known,cfg,side):
    # Simulate from the masked root just as the deployed planner does.
    # No later official action or carbon map is used to generate features.
    path=[]
    for d in range(1,10):
        views,x=v._g4_batch(states,known,cfg)
        mv,rc,nn=v._G4.forward_batch(x)
        _,base,features=v._g6_inputs(states,side,cfg,nn)
        gate=np.clip((299-states[0].step-2)/10,0.,1.)
        path.append(np.r_[base[1]-base[0],(features[1]-features[0])*gate])
        if d==9:
            break
        lm,lr,_=v._LIGHT_NET.forward_batch(x)
        mix=.29 if d<=2 else .17
        a=mix*mv+(1-mix)*lm
        b=mix*rc+(1-mix)*lr
        actions=[v.decode_actions(view,a[i],b[i],cfg) for i,view in enumerate(views)]
        states=[v.step_state(board,actions[2*i],actions[2*i+1],cfg) for i,board in enumerate(states)]
    # One training row per pair, not nine correlated observations.
    return np.average(path,axis=0,weights=[.08,.07,.1,.1,.11,.12,.13,.14,.15])


def collect(out,baseline):
    v=frozen(baseline)
    exec((HERE/'value6.py').read_text(),v.__dict__)
    v._G4=v._G4Network((out/'network.xz').read_bytes())
    games={'local':records(),'online':readlogs(out/'online.jsonl.gz')}
    splits=partitions(games)
    public={r['layout'] for r in json.loads((out/'manifest.json').read_text())}
    assert not public.intersection(splits)
    samples=[]
    for source,items in games.items():
        episodes=readlogs(out/('forks.jsonl.gz' if source=='local' else 'online-forks.jsonl.gz'))
        groups=defaultdict(dict)
        for item in episodes:
            groups[item['layout'],item['seat']][item['turn']]=item
        for game in items:
            key=game['layout_sha256']
            side=game['side']
            roots=groups[key,side]
            assert sorted(roots)==(schedule(game) if source=='local' else turns(game))
            st,env=reset(game)
            track=history(v,st[0].observation.players,side)
            cfg=env.configuration
            for t,(acts,cash) in enumerate(game['actions_and_post_cash']):
                if t in roots and roots[t]['branches']:
                    root=roots[t]
                    a,b=root['branches']
                    j,k=[r['steps'][0][0] for r in (a,b)]
                    assert j==acts and k[side]!=j[side] and k[1-side]==j[1-side]
                    _,_,_,_,board,known=observed(v,st,env,side,track)
                    future=[v._step(board,side,m[side],m[1-side],cfg) for m in (j,k)]
                    z=features(v,future,known,cfg,side)
                    ids=dict(idgen._id_dict)
                    first=deepcopy(track[0])
                    first.update(benchmark.observe(st,side,t))
                    delta=label(v,st,env,ids,first,side,b)-label(v,st,env,ids,first,side,a)
                    idgen.reset()
                    idgen._id_dict.update(ids)
                    samples.append(dict(seed=game['seed'],seat=side,turn=t,source=source,
                      layout=key,loss=root['loss'],split=splits[key],style=root['style'],
                      cash10=delta[0],cash20=delta[1],target=delta[2],base=z[0],x=z[1:].tolist()))
                if t>=max(roots):
                    break
                track[0].update(benchmark.observe(st,side,t))
                track[1].update(st[0].observation.players,side)
                assert step(st,env,acts)==cash
    return samples


def arrays(rows):
    return tuple(np.array([r[k] for r in rows]) for k in ('x','base','target','cash20'))


def fit(rows,prior,ridge):
    x,b,y,_=arrays(rows)
    # Anchor parameter updates at the G4 value coefficients. Shrink strongly
    # on a small sample and use Huber weights for large outcome differences.
    w=np.ones(len(rows))
    for _ in range(6):
        z=x.T*w
        coef=prior+np.linalg.solve(z@x+np.eye(x.shape[1])*ridge,z@(y-b-x@prior))
        w=np.minimum(1.,120./(np.abs(y-b-x@coef)+1.e-5))
    return coef


def metric(rows,coef):
    x,b,y,cash=arrays(rows)
    guess=b+x@coef
    return dict(n=len(rows),maps=len({r['layout'] for r in rows}),
                mae=float(np.abs(y-guess).mean()),cash_mae=float(np.abs(cash-guess).mean()),
                sign=float(np.mean(np.sign(guess)==np.sign(y))))


def report(samples):
    prior=np.r_[json.loads((PREV/'evidence/calibration.json').read_bytes())['coef'],np.zeros(6)]
    tr,va,te=([r for r in samples if r['split']==s] for s in ('train','valid','test'))
    choices={str(k):fit(tr,prior,k) for k in [2e5,1e6,5e6,2e7]}
    choices['frozen']=prior
    valid={k:metric(va,c) for k,c in choices.items()}
    key=min(valid,key=lambda k:valid[k]['mae']+.3*valid[k]['cash_mae'])
    coef=choices[key]
    return dict(counts=Counter(r['source'] for r in samples),loss_roots=sum(r['loss'] for r in samples),
                validation=valid,selected=key,coef=coef.tolist(),train=metric(tr,coef),
                old_test=metric(te,prior),test=metric(te,coef),
                test_by_source={s:metric([r for r in te if r['source']==s],coef) for s in ('online','local')})


if __name__=='__main__':
    out,baseline=map(Path,sys.argv[1:3])
    samples=collect(out,baseline)
    result=report(samples)
    if '--verify' in sys.argv:
        assert json.loads((out/'calibration.json').read_bytes())==result
        assert readlogs(out/'features.jsonl.gz')==samples
    else:
        save(samples,out/'features.jsonl.gz')
        write(out/'calibration.json',result)
    print(result['counts'],result['selected'],result['old_test'],result['test'])

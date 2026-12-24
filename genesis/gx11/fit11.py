"""Matched training. Validation is common to every actor. Never inspect test in fit."""
from plan11 import *
import torch,importlib
import train as old
from actor11 import base,make_parent,check
from train import KEYS,Frozen,param,features
from contextlib import contextmanager
dev='mps'

def settings():
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1)
    assert read(E/'collect.json')==dict(plan=sha(E/'plan.json'),collector=sha(HERE/'collect11.py'),roll=sha(GEN/'gx10/rollout.py'))
    spec=read(E/'plan.json')
    hp=spec['fit']
    assert hp['kl']==old.FIT['kl'] and hp['drift']==old.FIT['drift']
    m=make_parent();weights,_=base(m)
    net=m._v6entry._S['net']
    group=importlib.import_module(m._V6_ROOT+'.model.group')
    fr=Frozen(net,group,dev)
    return spec,hp,weights,net,group,fr

def raw(split,spec):
    rows=[m for m in spec['maps'] if m['split']==split]
    data=[];inventory=[]
    for row in rows:
        path=W/'pairs'/('%04d.npz'%row['index'])
        with np.load(path) as f:
            assert int(f['seed'])==row['seed']
            d={k:f[k] for k in f.files if k!='seed'}
        n=len(d['idx']);assert d['out'].shape==(n,2,2,3)
        assert n>0 and np.all(d['idx'][:,8]>=d['idx'][:,1])
        if row['partner']=='X10':assert np.array_equal(d['out'][:,0],d['out'][:,1])
        d['game']=np.full(n,row['index'])
        data.append(d);inventory.append(dict(seed=row['seed'],index=row['index'],pairs=n,sha=sha(path)))
    save(E/(split+'-rows.json'),inventory)
    z={k:np.concatenate([d[k] for d in data]) for k in data[0]}
    h=z['hard'].any(1);idx=z['idx']
    save(E/(split+'-stats.json'),dict(maps=len(rows),pairs=len(idx),hard=int(h.sum()),categories=z['hard'].sum(0),
        reply_changed=int(idx[:,10].sum()),short=float(idx[:,1].mean()),long_requested=float(idx[:,8].mean()),
        actual_long=z['lengths'].mean((0,2)),both_ended=z['dones'].all(2).sum(0),recruit=int(idx[:,3].sum())))
    return z

def data(z,net,group,fr,weights,mode=None):
    # Validation averages the two long targets at the same roots. Every learner
    # sees exactly the same validation samples, and B doesn't alter validation.
    adv=z['out'][:,:,1].mean(1) if mode is None else z['out'][:,int('C' in mode),int('A' in mode)]
    r={**z,'adv':adv}
    d=features(r,net,group,dev)
    fr.prepare(param(weights,dev),d)
    return r,d

def compact(ev):
    return {k:v for k,v in ev.items() if k!='per_map'}

def train_one(mode,z,valid,env):
    spec,hp,weights,net,group,fr=env
    vt,vd=valid
    raw_tr,d=data(z,net,group,fr,weights,mode)
    p=param(weights,dev,True)
    opt=torch.optim.AdamW(list(p.values()),lr=hp['lr'],weight_decay=0.,foreach=False)
    torch.manual_seed(hp['seed'])
    rng=np.random.default_rng(hp['seed'])
    log=[]; best=float('inf'); patch=None
    n=len(z['idx']);hard=np.flatnonzero(z['hard'].any(1));seen=[]
    init=compact(fr.evaluate(p,vd,vt))
    for ep in range(1,hp['epochs']+1):
        perm=rng.permutation(n)
        if 'B' in mode:
            # Half ordinary data and half difficult roots. Same number of optimizer steps.
            perm[n//2:]=rng.choice(hard,n-n//2,replace=len(hard)<n-n//2)
            rng.shuffle(perm)
        seen.append(float(z['hard'][perm].any(1).mean()))
        for a in range(0,n,hp['batch']):
            j=torch.tensor(perm[a:a+hp['batch']],device=dev)
            batch={k:torch.index_select(v,0,j) for k,v in d.items()}
            opt.zero_grad(set_to_none=True)
            loss,_,_=fr.loss(p,batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(p.values()),1.,foreach=False)
            opt.step()
        ev=compact(fr.evaluate(p,vd,vt))
        assert np.isfinite(ev['loss'])
        log.append(dict(epoch=ep,**ev))
        if ev['loss']<best:
            best=ev['loss'];chosen=ep
            patch={k:v.detach().cpu().numpy().astype('e') for k,v in p.items()}
    out=dict(mode=mode,device=dev,torch=torch.__version__,steps=int(np.ceil(n/hp['batch']))*hp['epochs'],
             hard_seen=float(np.mean(seen)),train=compact(fr.evaluate(param(patch,dev),d,raw_tr)),
             validation_initial=init,validation=log,chosen=chosen)
    freeze(mode,patch,out,weights)

def freeze(label,patch,out,weights):
    path=E/(label+'.npz')
    assert set(patch)==set(KEYS) and not path.exists()
    diff={k:v.astype(float)-weights[k].astype(float) for k,v in patch.items()}
    norms={k:float(np.linalg.norm(v)) for k,v in diff.items()}
    assert np.isfinite(list(norms.values())).all()
    np.savez_compressed(path,**patch)
    out.update(script=sha(Path(__file__)),training_code=sha(GEN/'gx10/train.py'),plan=sha(E/'plan.json'),norms=norms,
        patch=sha(path),base=FROZEN,changed=sum(int(np.count_nonzero(v)) for v in diff.values()))
    save(E/(label+'.json'),out)

def perturb(env,valid):
    spec,hp,w,net,group,fr=env
    rng=np.random.default_rng(hp['perturb'])
    norms=read(E/'N.json')['norms']
    patch={}
    for k in KEYS:
        x=w[k].astype(float)
        v=rng.normal(size=x.shape)
        v/=np.linalg.norm(v)
        target=norms[k]
        lo=0.; hi=3*target
        options=[]
        # Use distance after the actual FP16 round-trip. No validation or score selection.
        for it in range(36):
            mid=(lo+hi)/2
            array=(x+v*mid).astype('e')
            size=np.linalg.norm(array.astype(float)-x)
            options.append((abs(size-target),array))
            if size>target:hi=mid
            else:lo=mid
        patch[k]=min(options,key=lambda a:a[0])[1]
    raw_va,d=valid
    out=dict(mode='R',device='none',seed=hp['perturb'],target_norms=norms,steps=0,
             validation=compact(fr.evaluate(param(patch,dev),d,raw_va)))
    freeze('R',patch,out,w)

def fit(modes):
    env=settings();spec,hp,w,net,group,fr=env
    tr=raw('train',spec)
    valid=data(raw('validation',spec),net,group,fr,w)
    for mode in modes:
        if not (E/(mode+'.json')).exists():
            if mode=='R':perturb(env,valid)
            else:train_one(mode,tr,valid,env)
        info=read(E/(mode+'.json'))
        assert info['script']==sha(Path(__file__)) and info['plan']==sha(E/'plan.json')
        check(mode)
    print('GPU training and bundle checks complete',flush=True)

def test():
    # No access to held-out labels before both full arena stages close.
    pick=read(E/'gate.json')['confirm']
    assert (E/'screen-results.json').exists() and (not pick or (E/'confirm-results.json').exists())
    env=settings();spec,hp,w,net,group,fr=env
    te=raw('test',spec)
    labels=VERSIONS+([pick] if pick and pick not in VERSIONS else [])
    out={}
    for mode in [None,'N','A','C','AC']:
        r,d=data(te,net,group,fr,w,mode)
        scores={'X10':fr.evaluate(param(w,dev),d,r)}
        for label in labels:
            with np.load(E/(label+'.npz')) as p:scores[label]=fr.evaluate(param(p,dev),d,r)
        out[mode or 'common']=scores
    save(E/'test.json',out)

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:fit(sys.argv[1:] or VERSIONS)

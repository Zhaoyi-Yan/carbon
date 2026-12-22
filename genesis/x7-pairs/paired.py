"""Small signed pairwise correction on frozen rollouts. No seed IDs, strategy IDs, ranks or future leaves as features."""
from common import *
from plan import protocol

AUX = ('net5','net14','net30','bank10','tree20','hire10','dead5','pressure5','old5','future6','win')
NAMES = ('cash','cargo','pressure','mark')+AUX+('votes','uncertainty')
SCALE = 180.
REG = .18


def difference(x):
    return x[...,0,:]-x[...,1,:]


def leaf_values(cases):
    from model import load_model
    _,forward=load_model(POLICY,gpu())
    leaves=[[l for r in item['predictions'] for l in r['leaves']] for item in cases]
    raw=np.asarray([[leaf['input'] for leaf in group] for group in leaves],dtype='f')
    q=np.asarray([[leaf['metrics'] for leaf in group] for group in leaves])
    n=len(cases)
    # position, original/adapted opponent, base/alternate move, D4, actor/foe, columns
    pred=forward(raw.reshape(-1,2,raw.shape[-1])).reshape(n,2,2,8,2,len(FIELDS))
    q=q.reshape(n,2,2,8,2,4)
    prior=np.load(BASE/'leaves.npz')['pred']
    np.testing.assert_allclose(pred[:190,0],prior,atol=.005,rtol=1e-5)
    return pred,q


def features(pred,metrics):
    v=difference(pred.astype('d'))
    q=difference(metrics)
    worlds=q[...,0]+v[...,FIELDS.index('net14')]
    x=np.concatenate([q,v[..., [FIELDS.index(k) for k in AUX]]],axis=-1)
    diff=(x[:,:,1]-x[:,:,0]).mean(axis=2)
    scores=worlds[:,:,1]-worlds[:,:,0]
    extra=np.stack([np.sign(scores).mean(axis=-1),
                    worlds[:,:,1].std(axis=-1)-worlds[:,:,0].std(axis=-1)],axis=-1)
    return scores.mean(axis=-1),np.concatenate([diff,extra],axis=-1)


def data(cases):
    pred,metrics=leaf_values(cases)
    scores,x=features(pred,metrics)
    assert x.shape==(235,2,len(NAMES)) and np.isfinite(x).all()
    flip,xf=features(pred[:,:,::-1],metrics[:,:,::-1])
    np.testing.assert_allclose(flip,-scores,atol=1e-6)
    np.testing.assert_allclose(xf,-x,atol=1e-6)
    with (BASE/'transfer_pairs.csv').open() as f:
        old=list(csv.DictReader(f))
    np.testing.assert_allclose(scores[:190,0],[float(r['nn_net14']) for r in old],atol=.005)
    np.savez_compressed(OUT/'features.npz',scores=scores,x=x)
    return scores,x


def optimize(x,base,y,seeds,train,val,f,device):
    import torch
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32,device=device)
    rms=np.maximum(np.sqrt(np.mean(x[train]**2,axis=0)),.001)
    def build(mask):
        # Each map has equal total weight before the bounded utility adjustment.
        counts=Counter(seeds[mask])
        weights=np.array([1./counts[k] for k in seeds[mask]]) * np.clip(abs(y[mask])/160,.25,2.)
        weights[y[mask]==0]=0.
        return (tensor(np.clip(x[mask]/rms,-3,3)),tensor(base[mask]/SCALE),
                tensor(np.sign(y[mask])),tensor(weights/weights.sum()))
    fit=build(train)
    valid=build(val)
    w=torch.nn.Parameter(torch.zeros(len(NAMES),device=device))
    assert w.is_mps
    opt=torch.optim.Adam([w],lr=.012,foreach=False)
    def loss(samples):
        z,b,t,p=samples
        score=b+(z*w).sum(dim=-1)
        return (torch.nn.functional.softplus(-score*t)*p).sum()
    curve=[]
    best=float('inf')
    for epoch in range(61):
        if epoch:
            opt.zero_grad(set_to_none=True)
            objective=loss(fit)+REG*w.square().sum()
            objective.backward()
            opt.step()
        with torch.no_grad():
            a,b=float(loss(fit)),float(loss(valid))
            assert np.isfinite(a+b)
            curve.append(dict(fold=f,epoch=epoch,train=a,validation=b))
            if b<best-1e-6:
                best,epoch_best,saved=b,epoch,w.detach().cpu().numpy().copy()
            if epoch-epoch_best>=9:
                break
    return rms,saved,epoch_best,curve


def apply_head(x,base,scale,w):
    return base+SCALE*(np.clip(x/scale,-3,3)@w)


def apply_all(x,base,fold,rms,weights):
    result=np.zeros_like(base)
    for f in range(FOLDS):
        pred=apply_head(x,base,rms[f],weights[f])
        result[fold==f]=pred[fold==f]
        result[fold==-1]+=pred[fold==-1]/FOLDS
    return result


def plan():
    return dict(script=sha(HERE/'paired.py'),value=FROZEN,features=list(NAMES),seed=SEED,
                reg=REG,scale=SCALE,lr=.012,epochs=60,patience=9,
                loss='map-balanced pair logistic loss, weight by abs(gap)/160 clipped to 0.25..2.0, skip ties',
                selection='minimum validation loss, identity at epoch 0 permitted. No training on external.',
                prior=sha(OUT/'protocol.json'))


def main():
    check()
    assert read(OUT/'protocol.json')==protocol()
    write(OUT/'pair_plan.json',plan())
    device=gpu()
    cases=list(records(OUT/'pairs.jsonl.gz'))
    assert len(cases)==235
    base,x=data(cases)
    fold=np.array([m['fold'] for m in cases])
    seeds=np.array([m['seed'] for m in cases])
    assert all(len({m['fold'] for m in cases if m[key]==v})==1
               for key in ('layout','seed') for v in {m[key] for m in cases})
    y=np.array([a['actual'][1]['margin']-a['actual'][0]['margin'] for a in cases[:190]])
    scales,weights,curve,models=[],[],[],[]
    for f in range(FOLDS):
        hold=fold[:190]==f
        val=fold[:190]==(f+1)%FOLDS
        train=~(hold|val)
        assert not set(seeds[:190][hold])&set(seeds[:190][train|val])
        assert not set(seeds[:190][val])&set(seeds[:190][train])
        rms,w,epoch,logs=optimize(x[:190,0],base[:190,0],y,seeds[:190],train,val,f,device)
        models.append(dict(fold=f,train=int(train.sum()),validation=int(val.sum()),test=int(hold.sum()),
                           epochs=len(logs)-1,selected=epoch))
        curve+=logs
        scales.append(rms)
        weights.append(w)
    emit('pair_curve',curve)
    file=OUT/'heads.npz'
    assert not file.exists()
    np.savez(file,scale=np.stack(scales),w=np.stack(weights))
    write(OUT/'pair_fit.json',dict(folds=models,parameters_per_model=len(NAMES),device=str(device),
        features=sha(OUT/'features.npz'),weights=sha(file),windows=sha(OUT/'replays.jsonl.gz'),
        rollouts=sha(OUT/'pairs.jsonl.gz')))


if __name__=='__main__':
    main()

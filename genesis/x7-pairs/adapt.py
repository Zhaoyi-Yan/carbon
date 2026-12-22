"""MPS-only fitting of the opponent correction. CPU rollout uses the saved arrays."""
from common import *

def fit(folder):
    import torch
    from torch import nn
    device=gpu()
    rng=np.random.default_rng(SEED)
    groups={r['game']:r['part'] for r in read(BASE/'split.json')}
    def dataset(part):
        d=dict(np.load(folder/(part+'.npz')))
        assert all(groups[g]==part for g in np.unique(d['game']))
        return d
    a,b=map(dataset,('train','validation'))
    mu=a['x'].mean(axis=(0,1),dtype='d').astype('f')
    sd=a['x'].std(axis=(0,1),dtype='d').clip(.05).astype('f')
    def batch(d):
        x=np.clip((d['x']-mu)/sd,-5,5)
        return [torch.from_numpy(z).to(device) for z in (x,d['l'],d['y'].astype('int64'))]
    x,l,y=batch(a)
    v,w,t=batch(b)
    net=nn.Sequential(nn.Linear(x.shape[-1],40),nn.Tanh(),nn.Dropout(.12),nn.Linear(40,1)).to(device)
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    assert next(net.parameters()).is_mps
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02,foreach=False)
    def correction(f):
        return 3*torch.tanh(net(f).squeeze(-1)/3)
    def ce(scores,lab):
        return nn.functional.cross_entropy(scores,lab)
    logs=[]
    best=float('inf')
    for e in range(19):
        if e:
            net.train()
            for ids in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/2048))):
                ix=torch.from_numpy(ids).to(device)
                c=correction(x.index_select(0,ix))
                loss=ce(l.index_select(0,ix)+c,y.index_select(0,ix))+.003*c.square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            logits=w+correction(v)
            val=ce(logits,t).item()
            logs.append(dict(epoch=e,validation_ce=val,hit=(logits.argmax(-1)==t).float().mean().item()))
            assert np.isfinite(val)
        if val<best:
            best=val
            at=e
            params=[p.detach().cpu().numpy().copy() for p in net.parameters()]
        if e-at>=4:
            break
    torch.mps.synchronize()
    emit('opponent_curve',logs)
    dest=OUT/'opponent.npz'
    assert not dest.exists()
    np.savez(dest,mu=mu,sd=sd,A=params[0].T,a=params[1],B=params[2].ravel(),b=params[3][0])
    predict=adapter(dest)
    # Frozen inference path must match the checkpoint selected by validation.
    data=b['l']+predict(b['x'])
    scores=data-data.max(axis=1,keepdims=True)
    check_ce=np.mean(np.log(np.exp(scores).sum(axis=1))-scores[np.arange(len(t)),b['y']])
    assert abs(check_ce-best)<.0001
    write(OUT/'opponent.json',dict(device=str(device),weights=sha(dest),selected=at,
        train_actions=len(a['x']),validation_actions=len(b['x']),epochs=len(logs)-1,
        train_games=len(np.unique(a['game'])),validation_games=len(np.unique(b['game'])),
        parameters=sum(p.size for p in params)))


def adapter(path):
    d=dict(np.load(path))
    def offset(inputs):
        x=np.clip((np.asarray(inputs,dtype='f')-d['mu'])/d['sd'],-5,5)
        z=np.tanh(x@d['A']+d['a'])@d['B']+d['b']
        return 3*np.tanh(z/3)
    return offset


if __name__=='__main__':
    check()
    fit(Path(sys.argv[1]))

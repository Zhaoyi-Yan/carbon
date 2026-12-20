"""Reinforce the economic value used to sample actions with clipped policy gradients."""
from train10 import *


def update(folder,stage):
    device=gpu()
    data=split(folder)
    net=Ledger().to(device)
    restore(net,folder/f'value{stage}.npz')
    with torch.no_grad():
        for par in net.parameters():
            par.copy_(par.half().float())
    metadata=readlog(folder/f'rollouts{stage}.jsonl.gz')
    assert len(metadata)==32 and all(r['version']==stage for r in metadata)
    tensorlist=[]
    for r in metadata:
        with np.load(folder/f"rl{stage}_{r['job']}.npz") as f:
            tensorlist.append(dict(f))
    def collect(k):
        return np.concatenate([r[k] for r in tensorlist if k in r],axis=0)
    x,y,mask,cash=(collect(k) for k in ('x','y','mask','cash'))
    assert len(x)==sum(len(a['steps']) for a in metadata)
    px,offset,coef,choice,logp,adv=[collect(f'p{i}') for i in range(6)]
    assert len(adv)==sum(a['policy_samples'] for a in metadata)>500
    rng=np.random.default_rng(48526+stage)
    valid=(data['split']=='valid') & (data['t']>=90)&(data['t']<230)
    replay=np.where(data['split']=='train')[0]
    vt=[tensor(a[valid],device) for a in (data['x'],data['y']/SCALE,data['cash'])]
    before=evaluate(net,*vt)[0]
    weight=tensor([39.,216.,195.,80.5],device)
    def probs(z,base,scale,idx):
        pred=net(z.reshape(-1,2,52))[:,:4]
        logits=base+scale[:,None]*(pred@weight).reshape(len(z),-1)
        return logits.log_softmax(1).gather(1,idx[:,None]).squeeze(1)
    def batch(ids):
        return [tensor(a[ids],device) for a in (px,offset,coef)]+[torch.tensor(choice[ids],dtype=torch.long,device=device)]
    with torch.no_grad():
        current=np.concatenate([probs(*batch(ids)).cpu().numpy() for ids in np.array_split(np.arange(len(adv)),20)])
    # The behavior policy uses the FP16 delivery checkpoint. Start at that same point.
    maxerr=float(abs(current-logp).max())
    assert maxerr<.004,maxerr
    advantages=np.clip((adv-adv.mean())/(adv.std()+1e-5),-2.5,2.5)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.003)
    changes=[]
    original=array(net)
    for epoch in range(4):
        perm=rng.permutation(len(adv))
        for sl in range(0,len(perm),192):
            ids=perm[sl:sl+192]
            newlp=probs(*batch(ids))
            ratio=torch.exp(newlp-tensor(logp[ids],device))
            a=tensor(advantages[ids],device)
            pg=-torch.minimum(ratio*a,ratio.clamp(.84,1.16)*a).mean()
            rl=rng.integers(len(x),size=448)
            pred=net(tensor(x[rl],device))
            z=tensor(y[rl]/SCALE,device)
            m=tensor(mask[rl],device)
            err_rl=F.smooth_l1_loss(pred[:,:6],z[:,:6],reduction='none',beta=.45)
            score=(err_rl*m[:,:6]).sum()/m[:,:6].sum().clamp(min=1.)
            win=F.softplus(-z[:,6]*(pred[:,6]+tensor(cash[rl],device)/450.))
            score+=.04*(win*m[:,6]).mean()
            demos=rng.choice(replay,448)
            anchor=err(net(tensor(data['x'][demos],device)),tensor(data['y'][demos]/SCALE,device),
                       tensor(data['cash'][demos],device)).mean()
            loss=.55*pg+score+.19*anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
        with torch.no_grad():
            newlog=np.concatenate([probs(*batch(ids)).cpu().numpy() for ids in np.array_split(np.arange(len(adv)),20)])
        ratio=np.exp(newlog-logp)
        changes.append(dict(kl=float(np.mean(ratio-1.-np.log(ratio))),surrogate=float(np.mean(
            np.minimum(ratio*advantages,np.clip(ratio,.84,1.16)*advantages)))))
    after=evaluate(net,*vt)[0]
    dest=folder/f'value{stage+1}.npz'
    params=array(net)
    assert np.isfinite(after)
    np.savez(dest,*[a.astype('<f2') for a in params])
    stats={}
    for hero in sorted(set(r['opponent'] for r in metadata)):
        group=[r for r in metadata if r['opponent']==hero]
        stats[hero]=dict(episodes=len(group),turns=sum(len(r['steps']) for r in group),
                    full=sum(r['full'] for r in group),policy_samples=sum(r['policy_samples'] for r in group))
    write(folder/f'update{stage}.json',dict(device=str(next(net.parameters()).device),round=stage+1,
            steps=len(x),samples=len(adv),adv_std=float(adv.std()),max_logprob_error=maxerr,epochs=changes,
            offline_before=before,offline_after=after,groups=stats,
            delta_norm=float(sum(((a-b)**2).sum() for a,b in zip(params,original))**.5),
            behavior=digest(folder/f'actor{stage}.py'),source=digest(folder/f'value{stage}.npz'),
            rollouts=digest(folder/f'rollouts{stage}.jsonl.gz'),weights=digest(dest)))


if __name__=='__main__':
    update(Path(sys.argv[1]),int(sys.argv[2]))

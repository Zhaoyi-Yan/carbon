"""Paired self-play policy improvement inside the existing autoregressive decoder.
No new trainable tensors at inference. The rollout value networks remain fixed.
"""
from core import *
import torch,importlib
import torch.nn.functional as F

KEYS=('dec.m2','dec.m2b','pol.stay','pol.dir','pol.sb','pol.db','rec.w','rec.b')
FIT=dict(seed=102401,epochs=14,batch=384,lr=0.00016,kl=0.8,drift=0.012,scale=0.18,score=0.14,
         choose='minimize validation pairwise loss including KL and drift, before reading test, report even if nonpositive',
         loss='weighted logistic on change in paired log odds vs parent. Advantage=tanh((two-sided win change + .14 * change in asinh score)/.18).')
def panel(rows):
    a=[];sums=[]
    for row in rows:
        p=R/'samples'/('%04d.npz'%row['index'])
        with np.load(p) as z:
            assert int(z['seed'])==row['seed']
            a.append(dict(tok=z['tok'],lg=z['lg'],idx=z['idx'],adv=z['adv'],game=np.full(len(z['idx']),row['index'])))
            sums.append(dict(index=row['index'],seed=row['seed'],pairs=len(z['adv']),last=int(z['last']),stats=z['stats'].tolist(),sha=sha(p)))
    return {k:np.concatenate([r[k] for r in a]) for k in a[0]},sums

def param(data,device,grad=False):
    return {k:torch.tensor(data[k].astype('f'),device=device,requires_grad=grad) for k in KEYS}

def features(data,net,gr,device):
    # Freeze everything before the decoder output projection. Fold the cyclic
    # permutations into the hidden batch, sharing one projection across orientations.
    a=data['tok'].reshape(-1,192)
    f=net.f
    h=(a-a.mean(1,keepdims=True))/np.sqrt(a.var(1,keepdims=True)+1e-5)
    h=h*f['dec.ln2.g']+f['dec.ln2.b']
    mid=np.maximum(h@f['dec.m1']+f['dec.m1b'],0)
    groups=mid.reshape(-1,4,96)[:,gr.REL.ravel(),:].reshape(-1,4,384)
    idx=data['idx']; lg=data['lg']
    adv=data['adv']
    signal=np.tanh((adv[:,0]+FIT['score']*adv[:,1])/FIT['scale'])
    # Keep equal, outcome-identical actions as regularization examples.
    def tensor(x):return torch.tensor(np.ascontiguousarray(x),device=device)
    return dict(z=tensor(data['tok']),h=tensor(groups.reshape(-1,2,4,384)),
                base=tensor(idx[:,3:5]==1),a=tensor(idx[:,5]),b=tensor(idx[:,6]),
                signal=tensor(signal.astype('f')),orig=tensor(lg))

class Frozen:
    def __init__(self,net,gr,device):
        self.ln=[torch.tensor(net.f['pol.ln.'+q],device=device) for q in ['g','b']]
        self.move=list(map(int,gr.MOVE_G[1:]))
    def forward(self,p,data):
        h=data['h'].reshape(-1,384)
        z=(h@p['dec.m2'].reshape(48,384).T+p['dec.m2b']).reshape(-1,192)+data['z'].reshape(-1,192)
        v=F.layer_norm(z,(192,),*self.ln,1.e-5).reshape(-1,4,48)
        stay=(v.mean(1)*p['pol.stay']).sum(-1)+p['pol.sb']
        move=(v*p['pol.dir']).sum(-1)+p['pol.db']
        worker=torch.stack([stay]+[move[:,i] for i in self.move],1)
        rec=z.reshape(-1,4,48).mean(1)@p['rec.w'].T+p['rec.b']
        rec=torch.cat([rec,rec[:,:2]*0],-1)
        return torch.where(data['base'].reshape(-1,1),rec,worker).reshape(-1,2,5)
    def prepare(self,p,data):
        with torch.no_grad():data['ref']=self.forward(p,data).detach()
    def loss(self,p,d):
        diff=self.forward(p,d)-d['ref']
        orig=d['orig']; lg=orig+diff
        def take(x):return diff[:,0].gather(1,d[x][:,None])[:,0]
        gap=take('b')-take('a')
        signal=d['signal']
        term=(signal.abs()*F.softplus(-signal.sign()*gap)).mean()
        ref=F.log_softmax(orig,-1)
        kl=(ref.exp()*(ref-F.log_softmax(lg,-1))).sum(-1).mean()
        drift=diff.square().mean()
        return term+FIT['kl']*kl+FIT['drift']*drift,kl,lg
    @torch.no_grad()
    def evaluate(self,p,d,raw):
        trunc={k:v.detach().half().float() for k,v in p.items()}
        loss,kl,lg=self.loss(trunc,d)
        out=lg.cpu().numpy(); orig=raw['lg']
        i=raw['idx']; a,b=i[:,5:7].T
        assert np.all(orig[:,0].argmax(1)==a)
        new=out[:,0].argmax(1)
        changed=(new!=a)
        delta=raw['adv']; signal=d['signal'].cpu().numpy()
        # Only count measured switches, never invent rewards for a third action.
        obs=(new==b); gain=obs*signal
        def stat(x):return float(np.mean(x)) if len(x) else None
        def permap(x):return [stat(x[raw['game']==g]) for g in np.unique(raw['game'])]
        return dict(loss=float(loss),kl=float(kl),pairs=len(i),switched=int(changed.sum()),observed=int(obs.sum()),
                unobserved=int((changed & ~obs).sum()),anchors_changed=stat(orig[:,1].argmax(1)!=out[:,1].argmax(1)),
                gain_per_map=stat(permap(gain)),gain_when_changed=stat(signal[obs]),value_win_delta=stat(delta[obs,0]),
                per_map=permap(gain))

def main():
    assert torch.backends.mps.is_available()
    device='mps';torch.set_num_threads(1)
    rng=np.random.default_rng(FIT['seed'])
    torch.manual_seed(FIT['seed'])
    plan=read(E/'plan.json')
    assert read(R/'sample-plan.json')==dict(plan=sha(E/'plan.json'),collector=sha(HERE/'rollout.py'),core=sha(HERE/'core.py'))
    save(E/'fit-plan.json',dict(**FIT,keys=KEYS,script=sha(Path(__file__)),**read(R/'sample-plan.json')))
    arch=make_parent(); weights,_=unpack(arch)
    net=arch._v6entry._S['net']
    gr=importlib.import_module(arch._V6_ROOT+'.model.group')
    fixed=Frozen(net,gr,device)
    init=param(weights,device)
    p=param(weights,device,True)
    opt=torch.optim.AdamW(list(p.values()),lr=FIT['lr'],weight_decay=0.,foreach=False)
    archive=[]
    def part(name):
        raw,checks=panel([x for x in plan['maps'] if x['split']==name])
        archive.extend(checks)
        feat=features(raw,net,gr,device)
        fixed.prepare(init,feat)
        return raw,feat
    tr,train=part('train')
    va,valid=part('validation')
    initial=fixed.evaluate(p,valid,va);log=[];best=float('inf')
    for epoch in range(1,FIT['epochs']+1):
        perm=rng.permutation(len(tr['lg']))
        for offset in range(0,len(perm),FIT['batch']):
            j=torch.tensor(perm[offset:offset+FIT['batch']],device=device)
            mini={k:torch.index_select(v,0,j) for k,v in train.items()}
            opt.zero_grad(set_to_none=True)
            loss,kl,_=fixed.loss(p,mini)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(p.values()),1.,foreach=False)
            opt.step()
        ev=fixed.evaluate(p,valid,va)
        log.append(dict(epoch=epoch,**ev))
        if ev['loss']<best:
            best=ev['loss'];chosen=epoch
            patch={k:v.detach().cpu().numpy().astype('e') for k,v in p.items()}
    # Freeze before constructing any test features or starting a single arena game.
    np.savez_compressed(E/'actor.npz',**patch)
    assert all(np.isfinite(v).all() for v in patch.values())
    final=param(patch,device)
    te,test=part('test')
    save(E/'samples.json',archive)
    out=dict(plan=sha(E/'fit-plan.json'),weights=sha(E/'actor.npz'),device=device,pytorch=torch.__version__,
             parameters=sum(x.size for k,x in weights.items() if k!='__cfg__'),optimized=sum(v.size for v in patch.values()),
             different=sum(int(np.count_nonzero(weights[k]!=v)) for k,v in patch.items()),chosen=chosen,epochs=log,
             validation_initial=initial,train=fixed.evaluate(final,train,tr),test_initial=fixed.evaluate(init,test,te),
             test=fixed.evaluate(final,test,te),stats=np.sum([m['stats'] for m in archive],axis=0),
             sample_hash=sha(E/'samples.json'),pairs=sum(m['pairs'] for m in archive),
             baseshare=float(np.mean(tr['idx'][:,3])),terminal_pair_fraction=float(np.mean(tr['idx'][:,8])))
    save(E/'fit.json',out)
    print('Frozen actor exported')
if __name__=='__main__':main()

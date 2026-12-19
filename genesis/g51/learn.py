"""From random initialization, train both sides with on-policy clipped actor-critic."""
import argparse
from pathlib import Path
import hashlib
import json
import time
from environment import Kernel, make, public, observe_batch
from core import Memory, encode, select, twin, np, N_GLOBAL, N_FEATURES
from network import PPO, torch
from reward import assets, shaped
from torch.nn import functional as F

SEED=6318701
GAMMA=.993
LAMBDA=.92


def save(model,path):
    np.savez_compressed(path,**{k:p.detach().cpu().numpy() for k,p in model.state_dict().items()})
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    m=PPO()
    with np.load(path,allow_pickle=False) as w:
        m.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
    return m


def distribution(logits,masks,picks):
    logits=logits.masked_fill(~masks,-1e8)
    logp=F.log_softmax(logits,dim=-1)
    return logp.gather(-1,picks.unsqueeze(-1)).squeeze(-1),-(logp.exp()*logp).sum(-1)


def advantages(rewards,values,alive,stops):
    out=np.zeros_like(rewards,dtype='f')
    tail=np.zeros_like(rewards[0])
    for i in range(len(rewards)-1,-1,-1):
        future=values[i+1] if i+1<len(values) else 0.
        td=rewards[i]+GAMMA*(1.-stops[i])*future-values[i]
        tail=(td+GAMMA*LAMBDA*(1.-stops[i])*tail)*alive[i]
        out[i]=tail
    return out


class Buffer:
    def __init__(self,n,steps=299):
        self.n=n
        self.steps=steps
        self.x=np.empty((steps,n,12,5,N_FEATURES),np.float32)
        self.prior=np.empty((steps,n,12,5),'f')
        self.global_x=np.empty((steps,n,N_GLOBAL),'f')
        self.acts=np.empty((steps,n,12),np.int8)
        self.mask=np.empty_like(self.prior,bool)
        self.reward=np.zeros((steps,n),'f')
        self.alive=np.zeros((steps,n),bool)
        self.stop=np.ones((steps,n),bool)

    def put(self,t,x,prior,g,acts,mask):
        self.x[t]=x
        self.prior[t]=prior
        self.global_x[t]=g
        self.acts[t]=acts
        self.mask[t]=mask

    def final(self):
        active=self.alive.reshape(-1)
        self.global_x[~self.alive]=0
        flat=lambda a:torch.from_numpy(a.reshape(-1,*a.shape[2:])[active])
        return flat(self.x),flat(self.prior),flat(self.acts).long(),flat(self.mask),flat(self.global_x)


@torch.no_grad()
def play(kernel,model,initial,buf,rng,temp):
    device=next(model.parameters()).device
    n=len(initial)
    states=initial.copy()
    mem=Memory(2*n)
    b=public(states)
    potential=assets(b,states["carbon"],0)
    for t in range(buf.steps):
        both=twin(b)
        belief=mem.see(both,observe_batch(states,both),t)
        x,prior,g=encode(both,belief,t)
        residual=model.scores(torch.from_numpy(x).to(device),torch.from_numpy(g).to(device)).cpu().numpy()
        acts,mask=select(both,prior+residual,rng,temp)
        mem.remember(both)
        buf.put(t,x,prior,g,acts,mask)
        live=states['done']==0
        kernel.advance(states,np.stack(np.split(acts,2),axis=1))
        after=public(states)
        new_assets=assets(after,states["carbon"],t+1)
        done=states['done']
        over=(done!=0)|(t==298)
        side=np.sign(after[4][:,0]-after[4][:,1])
        side=np.where(done==1,-1.,np.where(done==2,1.,side))
        r=shaped(b[4],after[4],potential,new_assets,over,side,t==49 and buf.steps==50)
        buf.reward[t]=np.concatenate((r,-r))
        buf.alive[t]=np.tile(live,2)
        buf.stop[t]=np.tile(over|(t+1==buf.steps),2)
        b,potential=after,new_assets
    return states


def update(model,optim,buf,temp,epochs=3,batch=1024):
    device=next(model.parameters()).device
    x,prior,acts,mask,g=(a.to(device) for a in buf.final())
    live=buf.alive
    with torch.no_grad():
        val=np.zeros_like(buf.reward)
        val[live]=model.critic(g).squeeze(-1).cpu().numpy()
        adv=advantages(buf.reward,val,live,buf.stop)[live]
        ret=torch.from_numpy(adv+val[live]).to(device)
        adv=torch.from_numpy((adv-adv.mean())/(adv.std()+1.e-6)).clamp(-4,4).to(device)
        old=[]
        for s in range(0,len(g),batch):
            ids=slice(s,s+batch)
            logits=(prior[ids]+model.scores(x[ids],g[ids]))/temp
            old.append(distribution(logits,mask[ids],acts[ids])[0])
        old=torch.cat(old)
    stats=[]
    for _ in range(epochs):
        epoch_stats=[]
        for ix in torch.randperm(len(g)).to(device).split(batch):
            logits=(prior[ix]+model.scores(x[ix],g[ix]))/temp
            chosen,entropy=distribution(logits,mask[ix],acts[ix])
            valid=mask[ix].sum(-1)>1
            logratio=chosen-old[ix]
            ratio=logratio.exp()
            a=adv[ix,None]
            policy=-torch.minimum(ratio*a,ratio.clamp(.83,1.17)*a)
            # Conditional per-worker ratios, one team GAE, fixed order.
            den=valid.sum().clamp_min(1)
            actor=(policy*valid).sum()/den
            entropy=(entropy*valid).sum()/den
            critic=F.smooth_l1_loss(model.critic(g[ix]).squeeze(-1),ret[ix])
            loss=actor+.32*critic-.003*entropy
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.65)
            optim.step()
            with torch.no_grad():
                kl=((ratio-1-logratio)*valid).sum()/den
                epoch_stats.append(torch.stack((actor,critic,entropy,kl)))
        # Only one synchronization per epoch for metrics on MPS.
        stats.extend(torch.stack(epoch_stats).cpu().tolist())
        if np.mean(stats[-max(1,len(g)//batch):],axis=0)[3]>.025:
            break
    assert np.isfinite(stats).all()
    return dict(zip(('policy_loss','value_loss','entropy','kl'),np.mean(stats,axis=0)))


def initialize(seed=SEED,device='cpu'):
    if device=='mps' and not torch.backends.mps.is_available():
        raise RuntimeError('GPU requested but Apple MPS is unavailable')
    torch.set_num_threads(1 if device=='mps' else 3)
    torch.manual_seed(seed)
    return PPO().to(device)


def train(folder,count,n,device='cpu',seed=SEED,batch=1024,first_map=631000000):
    rng=np.random.default_rng(seed)
    net=initialize(seed,device)
    assert all(p.device.type==device for p in net.parameters())
    kernel=Kernel(folder)
    buffers={h:Buffer(2*n,h) for h in (50,299)}
    optimizer=torch.optim.Adam([dict(params=net.actor.parameters(),lr=.00032),
                                dict(params=net.critic.parameters(),lr=.00085)])
    history=[]
    first=save(net,folder/'random.npz')
    for it in range(count):
        start=time.monotonic()
        seeds=list(range(first_map+n*it,first_map+n*(it+1)))
        buf=buffers[299 if it%6==5 else 50]
        temp=1.15-.3*it/max(1,count-1)
        optimizer.param_groups[0]['lr']=.00032*(1.-.62*it/count)
        games=play(kernel,net,make(seeds),buf,rng,temp)
        stats=update(net,optimizer,buf,temp,batch=batch)
        history.append(dict(round=it+1,horizon=buf.steps,temp=temp,seconds=time.monotonic()-start,
            seed0=seeds[0],games=n,steps=int(buf.alive.sum()//2),
            eliminated=int(np.count_nonzero(games['done'])),
            avg_cash=float(games['cash'].mean()),**stats))
        if (it+1)%8==0:
            save(net,folder/'intermediate.npz')
    digest=save(net,folder/'self.npz')
    meta=dict(device=str(next(net.parameters()).device),batch=batch,torch_version=str(torch.__version__),
              parameters=sum(p.numel() for p in net.parameters()),init_seed=seed,initial=first,sha256=digest,rounds=count,games=n*count,
              transitions=sum(r['steps'] for r in history),team_steps=2*sum(r['steps'] for r in history),
              history=history)
    (folder/'self.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(digest,meta['games'],meta['transitions'],history[-1])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('count',type=int)
    parser.add_argument('n',type=int)
    parser.add_argument('--device',choices=('cpu','mps'),default='cpu')
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--first-map',type=int,default=631000000)
    parser.add_argument('--batch',type=int,default=1024)
    train(**vars(parser.parse_args()))

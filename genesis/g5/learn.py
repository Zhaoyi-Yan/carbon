"""From random initialization, train both sides with on-policy clipped actor-critic."""
from pathlib import Path
import hashlib
import json
import time
import sys
from environment import Kernel, make, public, observe_batch
from core import Memory, assets, encode, select, twin, np, N_GLOBAL, N_FEATURES
import torch
from torch import nn
from torch.nn import functional as F

SEED=521997
GAMMA=.993
LAMBDA=.92


class PPO(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(N_FEATURES,48),nn.Tanh(),nn.Linear(48,16),
                                 nn.Tanh(),nn.Linear(16,1,bias=False))
        self.critic=nn.Sequential(nn.Linear(N_GLOBAL,64),nn.Tanh(),nn.Linear(64,32),
                                  nn.Tanh(),nn.Linear(32,1))
        with torch.no_grad():
            self.actor[-1].weight.mul_(.1)

    def scores(self,x):
        # Bound a correction so a network cannot negate a reserved destination.
        return 3.5*torch.tanh(self.actor(x).squeeze(-1)/3.5)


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


def shaped(previous,after,old_assets,new_assets,terminal,winner):
    # Potential-based shaping, cash-only score at termination. Return values
    # from the other seat have the opposite sign. No action labels are used.
    delta=after-previous-old_assets+GAMMA*new_assets*(~terminal[:,None])
    return ((delta[:,0]-delta[:,1])+terminal*winner*400.)/120.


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
    n=len(initial)
    states=initial.copy()
    mem=Memory(2*n)
    b=public(states)
    potential=assets(b,0)
    for t in range(299):
        both=twin(b)
        belief=mem.see(both,observe_batch(states,both),t)
        x,prior,g=encode(both,belief,t)
        residual=model.scores(torch.from_numpy(x)).numpy()
        acts,mask=select(both,prior+residual,rng,temp)
        mem.remember(both)
        buf.put(t,x,prior,g,acts,mask)
        live=states['done']==0
        kernel.advance(states,np.stack(np.split(acts,2),axis=1))
        after=public(states)
        new_assets=assets(after,t+1)
        done=states['done']
        over=(done!=0)|(t==298)
        side=np.sign(after[4][:,0]-after[4][:,1])
        side=np.where(done==1,-1.,np.where(done==2,1.,side))
        r=shaped(b[4],after[4],potential,new_assets,over,side)
        buf.reward[t]=np.concatenate((r,-r))
        buf.alive[t]=np.tile(live,2)
        buf.stop[t]=np.tile(over,2)
        b,potential=after,new_assets
    return states


def update(model,optim,buf,temp,epochs=3,batch=1024):
    x,prior,acts,mask,g=buf.final()
    live=buf.alive
    with torch.no_grad():
        val=np.zeros_like(buf.reward)
        val[live]=model.critic(g).squeeze(-1).numpy()
        adv=advantages(buf.reward,val,live,buf.stop)[live]
        ret=torch.from_numpy(adv+val[live])
        adv=torch.from_numpy((adv-adv.mean())/(adv.std()+1.e-6)).clamp(-4,4)
        old=[]
        for s in range(0,len(g),batch):
            ids=slice(s,s+batch)
            logits=(prior[ids]+model.scores(x[ids]))/temp
            old.append(distribution(logits,mask[ids],acts[ids])[0])
        old=torch.cat(old)
    stats=[]
    for _ in range(epochs):
        for ix in torch.randperm(len(g)).split(batch):
            logits=(prior[ix]+model.scores(x[ix]))/temp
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
                stats.append([float(actor),float(critic),float(entropy),float(kl)])
        if np.mean(stats[-max(1,len(g)//batch):],axis=0)[3]>.025:
            break
    assert np.isfinite(stats).all()
    return dict(zip(('policy_loss','value_loss','entropy','kl'),np.mean(stats,axis=0)))


def initialize():
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    return PPO()


def train(folder,count,n):
    rng=np.random.default_rng(SEED)
    net=initialize()
    kernel=Kernel(folder)
    buf=Buffer(2*n)
    optimizer=torch.optim.Adam([dict(params=net.actor.parameters(),lr=.0014),
                                dict(params=net.critic.parameters(),lr=.002)])
    history=[]
    first=save(net,folder/'random.npz')
    for it in range(count):
        start=time.monotonic()
        seeds=list(range(540000000+n*it,540000000+n*(it+1)))
        temp=1.2-.35*it/max(1,count-1)
        optimizer.param_groups[0]['lr']=.0014*(1.-.62*it/count)
        games=play(kernel,net,make(seeds),buf,rng,temp)
        stats=update(net,optimizer,buf,temp)
        history.append(dict(round=it+1,temp=temp,seconds=time.monotonic()-start,
            seed0=seeds[0],games=n,steps=int(buf.alive.sum()//2),
            eliminated=int(np.count_nonzero(games['done'])),
            avg_cash=float(games['cash'].mean()),**stats))
        if (it+1)%8==0:
            save(net,folder/'intermediate.npz')
    digest=save(net,folder/'self.npz')
    meta=dict(init_seed=SEED,initial=first,sha256=digest,rounds=count,games=n*count,
              transitions=sum(r['steps'] for r in history),team_steps=2*sum(r['steps'] for r in history),
              history=history)
    (folder/'self.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(digest,meta['games'],meta['transitions'],history[-1])


if __name__=='__main__':
    train(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))

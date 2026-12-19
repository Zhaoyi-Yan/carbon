"""Fine-tune the current policy on its own sampled trajectory against a black-box G4."""
import gzip
import json
import sys
from pathlib import Path
from environment import benchmark
from learn import Buffer, SEED, update, load, save, torch, shaped
from core import Memory, assets, encode, select, view_from_observation, np
from export import bundle
from protocol import G4, play
from simulator import orders
from zerosum_env.envs.carbon import carbon


def collect(games):
    buf=Buffer(len(games))
    for j,g in enumerate(games):
        assert g['status']=='completed' and not any(p['failure'] for p in g['players'])
        side=int(g['players'][0]['sha256']==G4)
        mem=Memory(1)
        st,env=benchmark.new_game(g['seed'],300)
        for t,(acts,cash) in enumerate(g['actions_and_post_cash']):
            obs=benchmark.observe(st,side,t)
            b=view_from_observation(obs)
            seen=mem.see(b,np.array([obs.carbon],dtype='f'),t)
            f,p,h=encode(b,seen,t)
            # Recreate only the learner's own sampled choices and their masks.
            sampled=orders(obs.players,acts)[:,side]
            forced=np.where(p<-1000,-1.e4,-100.)
            np.put_along_axis(forced,sampled[:,:,None].astype(int),0.,axis=-1)
            a,mask=select(b,forced)
            assert np.array_equal(a,sampled)
            buf.x[t,j],buf.prior[t,j],buf.global_x[t,j]=f[0],p[0],h[0]
            buf.acts[t,j],buf.mask[t,j]=a[0],mask[0]
            mem.remember(b)
            for i,action in enumerate(acts):
                st[i].action=action
            carbon.compute_next_board(st,env)
            assert [team[0] for team in st[0].observation.players]==cash
            after=view_from_observation(benchmark.observe(st,side,t+1))
            over=t+1==g['turns']
            winner=0 if g['winner'] is None else (1 if g['winner']==side else -1)
            r=shaped(b[4],after[4],assets(b,t),assets(after,t+1),np.array([over]),winner)
            buf.reward[t,j]=r[0]
            buf.alive[t,j]=True
            buf.stop[t,j]=over
    return buf


def adapt(folder,games):
    torch.set_num_threads(2)
    torch.manual_seed(SEED+1)
    model=load(folder/'self.npz')
    buf=collect(games)
    optim=torch.optim.Adam([dict(params=model.actor.parameters(),lr=.00035),
                            dict(params=model.critic.parameters(),lr=.0007)])
    stats=update(model,optim,buf,.78,epochs=3,batch=256)
    digest=save(model,folder/'policy.npz')
    info=dict(sha256=digest,transitions=int(buf.alive.sum()),stats=stats,
              games=[dict(seed=g['seed'],seat=int(g['players'][0]['sha256']==G4),
                     scores=g['scores'],turns=g['turns'],winner=g['winner']) for g in games])
    (folder/'adapt.json').write_text(json.dumps(info,indent=2)+'\n')
    print(digest,info['transitions'])


if __name__=='__main__':
    folder=Path(sys.argv[1])
    train=folder/'duel'
    train.mkdir(exist_ok=True)
    path=train/'G5-sampling.py'
    bundle(folder/'self.npz',path,True)
    games=play(train,Path(sys.argv[2]),path,True)
    adapt(folder,sorted(games,key=lambda g:(g['seed'],g['players'][0]['sha256'])))

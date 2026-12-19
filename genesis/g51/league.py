"""On-policy opening curriculum. Only workers in the arena import opponents."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys
from environment import benchmark
from core import Memory, encode, select, view_from_observation, np
from export import bundle
from protocol import G4, POOL, ROUNDS, splits, check
from reward import assets, shaped
from simulator import orders
from zerosum_env.envs.carbon import carbon

OPPONENTS={
    'G4':('genesis/g4/Genesis-G4.py',G4),
    'G5':('genesis/g5/Genesis-G5.py','201c5d49d0048ca9bd6fc0d403a58149c00873371b35add039a8bd4bfa3712b0'),
    'G2':('genesis/delivery/Genesis-G2.py','cea97b57d02b844703c55038a5a2db53892c8a59cb42b6c2a417062525e940f9'),
    'G3':('genesis/delivery/Genesis-G3.py','3b0afbca773c250ada93eb7b8cb180d19e9a3ec18ea82c060043038210648c08'),
    'G3R':('genesis/delivery/Genesis-G3R.py','592b58d5276d7199feb49aac123117e84de14a845bc46f2e4bf427d9d120938c'),
    'Orbit-V2':('v2/yan-QQ-Orbit-V2.py','9a73969d7a9abe8f7484a7c923c5decd510f5d5b3acffe30a1ac784ed64c96b5'),
    'Orbit':('yan-QQ-Orbit.py','16c89c5bae22499b0acd4464c0f96c32eb7426cdbb505a3c850c33ebf3b0bdfd'),
    'v9':('yan-QQ-v9.py','83bc00ca52ba42ece876830649c9bc488105e763179b62018558f555bb94fa9c'),
}


def game(task):
    root,path,name,seed,seat=task
    loc,digest=OPPONENTS[name]
    src=(root/loc).read_bytes()
    assert hashlib.sha256(src).hexdigest()==digest
    st,env=benchmark.new_game(seed,300)
    learner=benchmark.load_strategy('learner',path,source=path.read_bytes())
    learner._RNG=np.random.default_rng(2*seed+seat)
    rival=benchmark.load_strategy('rival',root/loc,source=src)
    rows=[]
    for t in range(50):
        for s in (0,1):
            worker=learner if s==seat else rival
            act=worker.agent(benchmark.observe(st,s,t),env.configuration)
            benchmark.validate_actions(act,st[0].observation.players[s])
            st[s].action=act
        acts=[p.action for p in st]
        carbon.compute_next_board(st,env)
        rows.append([acts,[p[0] for p in st[0].observation.players]])
        if any(p.status!='ACTIVE' for p in st):
            break
    return dict(seed=seed,seat=seat,opponent=name,sha256=digest,turns=len(rows),
                terminal=any(p.status!='ACTIVE' for p in st),actions_and_post_cash=rows)


def collect(games):
    """Reconstruct only the learner's conditional likelihoods, never rival labels."""
    from learn import Buffer
    buf=Buffer(len(games),50)
    for j,game_log in enumerate(games):
        side=game_log['seat']
        mem=Memory(1)
        st,env=benchmark.new_game(game_log['seed'],300)
        for t,(acts,cash) in enumerate(game_log['actions_and_post_cash']):
            obs=benchmark.observe(st,side,t)
            b=view_from_observation(obs)
            seen=mem.see(b,np.array([obs.carbon],dtype='f'),t)
            f,p,h=encode(b,seen,t)
            old=assets(b,np.array([st[0].observation.full_carbon]),t)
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
            new=assets(after,np.array([st[0].observation.full_carbon]),t+1)
            terminal=any(entry.status!='ACTIVE' for entry in st)
            winner=np.sign(st[side].reward-st[1-side].reward)
            buf.reward[t,j]=shaped(b[4],after[4],old,new,np.array([terminal]),winner,t==49)[0]
            buf.alive[t,j]=True
            buf.stop[t,j]=terminal or t==49
        assert terminal==game_log['terminal'] and (terminal or t==49)
    return buf


def run(folder,root,verify=False):
    from learn import update, load, save, torch
    if not verify:
        check(root/OPPONENTS['G4'][0])
    torch.set_num_threads(2)
    meta=json.loads((folder/'self.json').read_text())
    seeds,_=splits(folder)
    device=meta.get('device','cpu')
    torch.manual_seed(meta['init_seed']+1)
    model=load(folder/'self.npz').to(device)
    optimizer=torch.optim.Adam([dict(params=model.actor.parameters(),lr=.00008),
                                dict(params=model.critic.parameters(),lr=.0003)])
    history=[]
    import tempfile
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(6) as pool:
        scratch=Path(tmp)
        for r in range(ROUNDS):
            path=scratch/'rollout.py'
            spec=bundle(folder/'self.npz' if r==0 else scratch/'current.npz',path,True)
            jobs=[(root,path,name,seeds[r*len(POOL)+j],seat)
                  for j,name in enumerate(POOL) for seat in (0,1)]
            logfile=folder/f'league-{r}.jsonl.gz'
            if logfile.exists():
                data=[json.loads(b) for b in gzip.open(logfile)]
            else:
                assert not verify
                data=list(pool.map(game,jobs))
                for row in data:
                    row['learner']=spec['sha256']
                raw=''.join(json.dumps(row,separators=(',',':'))+'\n' for row in data).encode()
                logfile.write_bytes(gzip.compress(raw,mtime=0))
            assert len(data)==len(jobs)
            for row,(_,_,name,seed,seat) in zip(data,jobs):
                assert (row['opponent'],row['seed'],row['seat'])==(name,seed,seat)
                assert row['learner']==spec['sha256'] and row['sha256']==OPPONENTS[name][1]
            buf=collect(data)
            stats=update(model,optimizer,buf,.82,epochs=4,batch=192)
            digest=save(model,scratch/'current.npz')
            history.append(dict(rollout=spec,sha256=digest,transitions=int(buf.alive.sum()),
                         stats=stats,games=[{k:v for k,v in g.items() if k!='actions_and_post_cash'} |
                         {'cash':g['actions_and_post_cash'][-1][1]} for g in data]))
        info=json.dumps(dict(pool=OPPONENTS,history=history,sha256=digest),indent=2)+'\n'
        if verify:
            assert json.loads(info)==json.loads((folder/'league.json').read_text())
            assert digest==hashlib.sha256((folder/'policy.npz').read_bytes()).hexdigest()
        else:
            (folder/'policy.npz').write_bytes((scratch/'current.npz').read_bytes())
            (folder/'league.json').write_text(info)
    print(digest,sum(entry['transitions'] for entry in history))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),'--verify' in sys.argv)

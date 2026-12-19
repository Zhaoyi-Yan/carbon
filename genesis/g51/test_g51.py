"""Integrity, masked observations, PPO updates and artifact parity."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from environment import HERE,benchmark,make,public,observe_batch,Kernel
from core import Memory,STEP,encode,select,twin,visible,view_from_observation,np
from export import bundle
from learn import advantages,initialize,load,save,torch,Buffer,play,update,SEED
from protocol import splits,MPS_TRAIN
from zerosum_env.envs.carbon import carbon

DATA=Path(os.environ.get('G51_DATA',HERE/'evidence'))


class G51Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'only.py'
            cls.digest=bundle(DATA/'policy.npz',dest,protect=splits(DATA)[0]==MPS_TRAIN)
            cls.agent=benchmark.load_strategy('test_standalone',dest,source=dest.read_bytes())

    def test_build(self):
        self.assertLessEqual(self.digest['bytes'],10000000)
        self.assertEqual(self.digest,json.loads((DATA/'schedule.json').read_text())['candidate'])
        self.assertEqual(self.digest['sha256'],json.loads((DATA/'memory.json').read_text())['sha256'])
        TRAIN,TEST=splits(DATA)
        self.assertFalse(set(TRAIN)&set(TEST))
        self.assertEqual(len(set(TEST)),20)
        self.assertEqual(json.loads((DATA/'schedule.json').read_text())['seeds'],TEST)
        self.assertEqual(hasattr(self.agent,'_protect'),TRAIN==MPS_TRAIN)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(bundle(DATA/'self.npz',Path(tmp)/'sample.py',True),
                             json.loads((DATA/'league.json').read_bytes())['history'][0]['rollout'])

    def test_from_scratch(self):
        meta=json.loads((DATA/'self.json').read_text())
        model=initialize(meta['init_seed'])
        self.assertEqual(meta['parameters'],sum(p.numel() for p in model.parameters()))
        self.assertGreater(meta['parameters'],1000000)
        for name,key in [('self','sha256'),('random','initial')]:
            self.assertEqual(hashlib.sha256((DATA/(name+'.npz')).read_bytes()).hexdigest(),meta[key])
        initial=load(DATA/'random.npz')
        selfplay=load(DATA/'self.npz')
        final=load(DATA/'policy.npz')
        for a,b in zip(model.parameters(),initial.parameters()):
            self.assertTrue(torch.equal(a,b))
        for layer in ('actor','critic'):
            for a,b in ((initial,selfplay),(selfplay,final)):
                self.assertTrue(any(not torch.equal(x,y) for x,y in zip(getattr(a,layer).parameters(),
                                                                         getattr(b,layer).parameters())))

    def test_forward(self):
        m=load(DATA/'policy.npz')
        b=public(make([432,239,561,847]))
        a=twin(b)
        x,_,g=encode(a,Memory(8).see(a,np.zeros((8,225)),0),0)
        with torch.inference_mode():
            np.testing.assert_allclose(self.agent.actor(x,g),m.scores(torch.from_numpy(x),torch.from_numpy(g)),atol=2.e-5)
            np.testing.assert_allclose(self.agent.critic(g),m.critic(torch.from_numpy(g)).numpy()[:,0],atol=2.e-5)
            # Non-empty teams trigger the live-unit pool, unlike turn zero.
            x[:,0,:,0]=1.
            x[:,1,:,1]=1.
            x[:,:2,:,3:]=np.random.default_rng(88).normal(size=x[:,:2,:,3:].shape)
            np.testing.assert_allclose(self.agent.actor(x,g),m.scores(torch.from_numpy(x),torch.from_numpy(g)),atol=2.e-5)

    def test_legal_opening(self):
        st,env=benchmark.new_game(724301,300)
        for t in range(5):
            for seat in (0,1):
                obs=benchmark.observe(st,seat,t)
                # Run the tested standalone file in one seat only.
                cmd=self.agent.agent(obs,env.configuration) if seat==1 else {}
                benchmark.validate_actions(cmd,obs.players[seat])
                st[seat].action=cmd
            carbon.compute_next_board(st,env)
        self.assertTrue(st[0].observation.players[1][2])

    def test_masks_and_observation_parity(self):
        rng=np.random.default_rng(812)
        st,env=benchmark.new_game(772,300)
        mem=[Memory(1),Memory(1)]
        tampered=[Memory(1),Memory(1)]
        for t in range(70):
            for s in (0,1):
                ob=benchmark.observe(st,s,t)
                b=view_from_observation(ob)
                vis=visible(b)
                observed=np.array([ob.carbon])
                full=np.array([st[0].observation.full_carbon])
                np.testing.assert_array_equal(observed,full*vis)
                h=mem[s].see(b,observed,t)
                wrong=tampered[s].see(b,np.where(vis,observed,99.),t)
                for u,v in zip(h,wrong):
                    np.testing.assert_array_equal(u,v)
                x,p,g=encode(b,h,t)
                a,mask=select(b,p+self.agent.actor(x,g),rng)
                used=[STEP[pos,act] for pos,act,role in zip(b[0][0,0],a[0],b[1][0,0]) if role]
                used.extend(q for q,act in zip(b[3][0,0],a[0,10:]) if act)
                self.assertEqual(len(used),len(set(used)))
                self.assertTrue(mask[0,np.arange(12),a[0]].all())
                st[s].action=self.agent.commands(ob.players[s],a[0])
                benchmark.validate_actions(st[s].action,ob.players[s])
                mem[s].remember(b)
                tampered[s].remember(b)
            carbon.compute_next_board(st,env)

    def test_investment_reserve(self):
        b=public(make([712,713,714]))
        q,k,c,home,bank,tree=b
        q[:,0,0]=3
        k[:,0,0]=2
        tree[:,40]=2
        tree[1,3]=-2
        bank[:,0]=[55,50,57]
        scores=np.zeros((3,12,5))
        scores[:,10:,1]=10
        picks,mask=select(b,scores)
        np.testing.assert_array_equal(picks[:,10:],[ [0,0],[1,0],[1,0] ])

    def test_cutoff_retains_assets(self):
        from reward import shaped
        bank=np.array([[50.,50.]])
        held=np.array([[30.,0.]])
        over=np.array([True])
        start=held*0
        self.assertGreater(shaped(bank,bank,start,held,~over,0,True)[0],0)
        self.assertEqual(shaped(bank,bank,start,held,over,0,False)[0],0)

    def test_terminal_gae(self):
        r=np.array([[1.,2.],[3.,99.]],'f')
        v=np.ones_like(r)
        alive=np.array([[True,True],[True,False]])
        over=np.array([[False,True],[True,True]])
        adv=advantages(r,v,alive,over)
        self.assertEqual(adv[0,1],1.)
        self.assertEqual(adv[1,1],0.)
        self.assertEqual(adv[1,0],2.)

    def test_first_update(self):
        model=initialize()
        opt=torch.optim.Adam(model.parameters(),lr=.001)
        buf=Buffer(8,50)
        play(Kernel(os.environ['G51_KERNEL']),model,make([873,874,875,876]),buf,np.random.default_rng(SEED),1.)
        np.testing.assert_array_equal(buf.reward[:,:4],-buf.reward[:,4:])
        before={k:p.detach().clone() for k,p in model.named_parameters()}
        update(model,opt,buf,1.,epochs=1,batch=128)
        for root in ('actor.','critic.'):
            self.assertTrue(any(not torch.equal(before[k],p) for k,p in model.named_parameters() if k.startswith(root)))


if __name__=='__main__':
    unittest.main()

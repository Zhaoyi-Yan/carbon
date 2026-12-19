"""Run from the repository root after building the simulator and bundle."""
import json
import os
from pathlib import Path
import tempfile
import unittest
import sys

from build import build, HERE
from escape import escape_costs
from recover import recover
from policy import History, load_net, torch, np
from search import proposals, describe, choose, commands
from simulator import Kernel, pack, orders
sys.path.insert(0,str(HERE.parent))
import benchmark

OUT=Path(os.environ.get('GENESIS_DIR', HERE/'evidence'))
benchmark.configure_engine()
torch.set_num_threads(1)


class GenesisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel=Kernel(OUT)
        cls.net=load_net((OUT/'g1.npz').read_bytes())
        with np.load(OUT/'ranker.npz') as weights:
            cls.weights=dict(weights)
        cls.history=[]
        with (OUT/'fixture.jsonl').open() as f:
            _,cls.cfg=json.loads(next(f))
            cls.history=[json.loads(line) for line in f]

    def test_bundle_and_actions(self):
        expected=json.loads((OUT/'schedule.json').read_text())['candidate']
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bundle.py'
            result=build(OUT,path)
            self.assertEqual(result['sha256'],expected['sha256'])
            mod=benchmark.load_strategy('bundle',path)
            tracker=History()
            n,m,penalty=mod.BUDGET
            for obs in self.history[:41]:
                tracker.update(obs,self.cfg)
                got=mod.agent(obs,self.cfg)
                if obs['step'] in (0,10,40):
                    a,b,prior,f=proposals(self.net,tracker,obs,self.cfg,n,m)
                    x=choose(f,prior,self.weights,penalty)
                    self.assertEqual(commands(obs['players'][0],a[x]),got)
            self.assertEqual(mod.agent(self.history[0],self.cfg),
                             mod.agent(self.history[0],self.cfg))

    def test_unseen_cells_and_no_friendly_collisions(self):
        normal=History()
        altered=History()
        for obs in self.history:
            normal.update(obs,self.cfg)
            c=np.asarray(obs['carbon'],float)
            c[normal.visible==0]=99
            altered.update(dict(obs,carbon=c.tolist()),self.cfg)
            np.testing.assert_array_equal(normal.c,altered.c)
            if obs['step']%13==0:
                a,b,prior,x=proposals(self.net,normal,obs,self.cfg,64,32)
                self.assertTrue(np.isfinite(x).all())
                for i,plans in enumerate((a,b)):
                    _,dest,used,_,_,_=describe(obs['players'][i],plans)
                    for d,u in zip(dest,used):
                        self.assertEqual(len(np.unique(d[u])),sum(u))

    def test_production_restart(self):
        pl=[[43.37,{'a':64,'b':160},{},{}],[80,{'d':70,'e':154},{},{}]]
        obs=dict(step=125,player=0,players=pl)
        self.assertIn('RECCOLLECTOR',recover(obs,self.cfg,{}).values())
        pl[1][2]={'f':[159,0,'COLLECTOR']}
        self.assertEqual(recover(obs,self.cfg,{}),{'a':'RECCOLLECTOR'})
        pl[0][2]={'g':[63,0,'PLANTER']}
        self.assertEqual(recover(obs,self.cfg,{'g':'RIGHT'}),{'g':'RIGHT'})
        pl[0][2]={}
        obs['step']=297
        self.assertEqual(recover(obs,self.cfg,{}),{})
        obs['step']=73
        pl[0][0]=29
        self.assertEqual(recover(obs,self.cfg,{}),{})

    def test_escape_checks_carrier_before_collision(self):
        pl=[[80,{'a':64,'b':160},{'c':[65,100,'COLLECTOR']},{}],
            [0,{'d':70,'e':154},{'f':[67,0,'COLLECTOR']},{}]]
        obs=dict(step=125,player=0,players=pl,carbon=[0]*225)
        tracker=History()
        tracker.update(obs,self.cfg)
        replies=np.zeros((2,12),np.int8)
        replies[1,0]=4
        costs=escape_costs(obs,tracker,self.cfg,replies)
        self.assertEqual(costs[0,4],0)
        self.assertGreater(costs[0,2],costs[0,0])
        # Even when all sampled replies miss an ambush, preserve legal reachability.
        self.assertGreater(escape_costs(obs,tracker,self.cfg,replies[:1])[0,2],0)

    def test_fork_timing_and_terminal_stop(self):
        pl=[[80,{'a':64,'b':160},{'c':[63,20,'COLLECTOR']},{}],
            [80,{'d':70,'e':154},{},{}]]
        root=pack(pl,np.zeros(225),298)
        a=orders(pl,[{'c':'RIGHT'},{}])
        ys=self.kernel.forks(root,a,np.array([1],np.uint32))
        self.assertEqual(ys[0,0,0],20)
        np.testing.assert_array_equal(ys[:,0],ys[:,1])
        self.assertEqual(root['turn'][0],298)
        self.kernel.advance(root,a)
        self.kernel.advance(root,a)
        self.assertEqual(root['turn'][0],299)
        self.assertEqual(root['cash'][0,0],100)
        with self.assertRaises(ValueError):
            self.kernel.advance(root,a+7)

    def test_sole_survivor_and_tie_on_tree(self):
        pl=[[0,{'a':64,'b':160},{'c':[15,20,'COLLECTOR']},{'t':[16,10]}],
            [0,{'d':70,'e':154},{'f':[17,20,'COLLECTOR']},{}]]
        a=orders(pl,[{'c':'RIGHT'},{'f':'LEFT'}])
        b=pack(pl,np.zeros(225),53)
        self.kernel.advance(b,a)
        np.testing.assert_array_equal(b['cash'],[[40,0]])
        self.assertEqual(b['done'][0],2)
        pl[1][2]['f'][1]=21
        b=pack(pl,np.zeros(225),53)
        self.kernel.advance(b,a)
        self.assertEqual(b['unit'][0,0,0,2],41)


if __name__=='__main__':
    unittest.main()

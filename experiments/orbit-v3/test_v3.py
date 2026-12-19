"""Exercise the actual bundled candidate. Run test_v3.py OUTPUT_DIRECTORY."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
from types import ModuleType
import numpy as np

import samples
from build import HERE, MODES, make
from study import DIST, NB, V2_SHA
sys.path.insert(0,str(HERE.parents[1]))
import benchmark

benchmark.configure_engine()
benchmark.limit_math_threads()


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=ModuleType('orbit_v3')
        exec(compile((folder/'Orbit-V3.py').read_bytes(),'orbit.py','exec'),cls.m.__dict__)

    def board(self):
        return self.m.SimState(100,[0.]*225,[60.,60.],[{'b0':64,'b1':160},{'b2':70,'b3':154}],
                 [{'c0':[68,240.,'COLLECTOR'],'f0':[81,0.,'COLLECTOR'],'f1':[82,0.,'COLLECTOR']},
                  {'c1':[65,300.,'COLLECTOR'],'f2':[66,0.,'COLLECTOR']}],[{},{}])

    def test_frozen(self):
        src=(folder/'Orbit-V2.py').read_bytes()
        self.assertEqual(sha256(src).hexdigest(),V2_SHA)
        self.assertEqual((self.m._RISK,self.m._BLOCK,self.m._GUARD),(True,True,True))
        for name in MODES:
            self.assertEqual(make(src,name),(folder/(name+'.py')).read_bytes())

    def test_geometry_and_features(self):
        for i in range(225):
            self.assertEqual(list(self.m.NB4[i]),NB[i])
            self.assertEqual(list(self.m.RING_DIST[i]),DIST[i])
            self.assertEqual(set(self.m.NB8[i]),set(samples.risk.NB8[i]))
        p=self.board().to_players()
        self.assertEqual(samples.risk._transport_rows(p,199), self.m._transport_rows(p,199))

    def test_labels(self):
        frames=[]
        for t in range(4):
            players=self.board().to_players()
            players[0][2]['c0']=[68-t,240.-t*30.,'COLLECTOR']
            frames.append([dict(observation=dict(players=players),action={'c0':'LEFT'})])
        del frames[-1][0]['observation']['players'][0][2]['c0']
        self.assertEqual(samples.outcome(frames,0,0,'c0',68,240.),[1,1,1,0,0,0])
        frames[0][0]['observation']['players'][0][1]['b0']=65
        self.assertEqual(samples.outcome(frames,0,0,'c0',68,240.),[0,0,0,.75,.75,.75])

    def test_roles(self):
        b=self.board()
        for guard in (True,False):
            props,rewards=self.m._lane_orders(b,0,{'c0':'LEFT'},{'c1':'RIGHT'},np.zeros((5,225)),guard,199)
            self.assertTrue(props and rewards)
            for action in props:
                self.assertTrue(self.m._valid(b,0,action))
                self.assertEqual(action['c0'],'LEFT')
                self.assertEqual(action['f0'],'UP')
        del b.workers[1]['f2']
        self.assertEqual(self.m._lane_orders(b,0,{}, {},np.zeros((5,225)),True,199),([],[]))

    def test_multiple_steps_and_wrap(self):
        plans=self.m._lanes(14,{2},0,[],5)
        self.assertAlmostEqual(sum(w for w,_ in plans),1.)
        self.assertIn((0,1,2),[p for w,p in plans])
        for _,p in plans:
            self.assertLessEqual(len(p),5)
            self.assertNotIn(2,p[:-1])

    def test_payoff(self):
        m=self.m
        b=self.board()
        def value(i):
            return m._transport_values([b],i,m.DEFAULT_CFG,m._CLOCK())[0]
        self.assertAlmostEqual(value(0),-value(1),places=4)
        b.step=299
        b.cash=[120.,50.]
        self.assertEqual(value(0),70.)
        self.assertEqual(value(1),-70.)

    def test_no_overlap(self):
        rows=json.loads((HERE/'manifest.json').read_text())
        for k in ('layout','id'):
            folds={}
            for r in rows:
                self.assertEqual(folds.setdefault(r[k],r['split']),r['split'])
                if r['ours']:
                    self.assertEqual(r['split'],'orbit')

    def test_smoke(self):
        from zerosum_env.envs.carbon import carbon
        for i in (0,1):
            state,env=benchmark.new_game(71380,300)
            for t in range(6):
                obs=benchmark.observe(state,i,t)
                self.assertNotIn('full_carbon',obs)
                action=self.m.agent(obs,env.configuration)
                benchmark.validate_actions(action,obs.players[i])
                state[i].action=action
                carbon.compute_next_board(state,env)


if __name__=='__main__':
    folder=Path(sys.argv.pop(1))
    unittest.main()

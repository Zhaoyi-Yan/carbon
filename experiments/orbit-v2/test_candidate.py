"""Smoke tests for packaging, signs, boundaries and actual partial observations."""
import json
from pathlib import Path
import sys
from types import ModuleType
import unittest
import numpy as np

from dataset import HERE
from build import build
from critic import _forecast
sys.path.insert(0,str(HERE.parents[1]))
import benchmark

benchmark.limit_math_threads()
benchmark.configure_engine()
from zerosum_env.envs.carbon import carbon


class ValueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=ModuleType('v2')
        data=build((work/'yan-QQ-Orbit.py').read_bytes())
        assert data==(work/'yan-QQ-Orbit-V2.py').read_bytes()
        exec(compile(data,'submission.py','exec'),cls.m.__dict__)

    def test_artifact(self):
        with np.load(HERE/'value.npz') as f:
            models=[[f[f'arr_{idx+k}'] for k in range(6)] for idx in (0,6,12)]
        x=np.random.default_rng(9).uniform(0,1,(9,2,40)).astype(np.float32)
        v=_forecast(x,models)
        np.testing.assert_allclose(self.m._forecast(x,self.m._V2_PARAMS),v)
        np.testing.assert_allclose(self.m._forecast(x[:,::-1],self.m._V2_PARAMS),-v,atol=1e-5)

    def test_payoff(self):
        m=self.m
        s=m.SimState(260,[10.]*225,[128.,101.],[{'a':64,'b':160},{'c':70,'d':154}],
                     [{'f':[19,410.,'COLLECTOR']},{'g':[20,0.,'COLLECTOR']}],
                     [{'t':[83,32]},{}])
        def val(k):
            return m._state_values([s],k,m.DEFAULT_CFG,m._CLOCK())[0]
        self.assertAlmostEqual(val(0),-val(1),places=5)
        self.assertGreater(abs(val(0)-m._economic(s,0,m.DEFAULT_CFG)),.001)
        s.step=299
        self.assertEqual(val(0),27.)
        self.assertEqual(val(1),-27.)

    def test_observations(self):
        m=self.m
        for i in (0,1):
            state,env=benchmark.new_game(251719,300)
            for t in range(6):
                obs=benchmark.observe(state,i,t)
                self.assertNotIn('full_carbon',obs)
                action=m.agent(obs,env.configuration)
                benchmark.validate_actions(action,obs.players[i])
                state[i].action=action
                carbon.compute_next_board(state,env)
            self.assertGreater(m._S_STATS['searched'],0)

    def test_splits(self):
        records=json.loads((HERE/'manifest.json').read_text())
        for key in ('id','layout'):
            seen={}
            for r in records:
                self.assertEqual(seen.setdefault(r[key],r['split']),r['split'])
        online={r['id'] for r in json.loads((HERE/'orbit-online.json').read_text())}
        self.assertTrue(all(r['split']=='orbit' for r in records if r['id'] in online))


if __name__=='__main__':
    work=Path(sys.argv.pop(1))
    unittest.main()

"""Fast deterministic checks for transportable inference, pairing and masks."""
import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest

from common import HERE, benchmark
from bundle import build
from arena_batch import STAGE1, CONFIRM, passed
from branches import LOG
import numpy as np


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=Path(os.environ.get('G4_DIR',HERE/'evidence'))
        cls.baseline=Path(os.environ['G4_V2'])
        with tempfile.TemporaryDirectory() as tmp:
            candidate=Path(tmp)/'g4.py'
            cls.fingerprint=build(cls.folder,cls.baseline,candidate)
            cls.v=benchmark.load_strategy('test_g4',candidate,source=candidate.read_bytes())

    def test_submission(self):
        self.assertLessEqual(self.fingerprint['bytes'],10_000_000)
        if (self.folder/'schedule.json').exists():
            plan=json.loads((self.folder/'schedule.json').read_text())
            self.assertEqual(self.fingerprint,plan['candidate'])
        self.assertFalse(set(STAGE1)&set(CONFIRM))
        self.assertFalse({json.loads(r)['seed'] for r in gzip.open(LOG)}&set(STAGE1+CONFIRM))

    def test_common_reply(self):
        v=self.v
        m=np.array([42.,-10.,53.,-18.,44.,-8.])
        np.testing.assert_allclose(v._g4_combine(m,np.array([.6,.4])),
            v._g4_combine(m+np.tile([800.,-40.],3),np.array([.6,.4])))
        self.assertEqual(v._g4_combine(m,np.array([.6,.4]))[0],0)

    def test_observed_only_and_clock(self):
        v=self.v
        st,env=benchmark.new_game(74901592,300)
        obs=benchmark.observe(st,0,0)
        self.assertNotIn('full_carbon',obs)
        a=v.agent(obs,env.configuration)
        benchmark.validate_actions(a,obs.players[0])
        # No worker sees anything on turn zero, even if a non-view cell changes.
        obs['carbon']=[100.]*225
        self.assertEqual(a,v.agent(obs,env.configuration))
        self.assertEqual(v._G4_TRACE['turns'],1)
        old=v._CLOCK
        try:
            # Simulate a root which exhausted the refinement window.
            v._CLOCK=lambda:1.
            anchor={'player-0-recrtCenter-0':'RECCOLLECTOR'}
            original=v._choose
            times=iter([0.,.51])
            v._CLOCK=lambda: next(times)
            v._choose=lambda *args: anchor
            self.assertEqual(v.agent(obs,env.configuration),anchor)
            self.assertEqual(v._G4_TRACE['deadline'],1)
            board=v.SimState.from_obs(obs,[0.]*225)
            # Verify bounded state memory and correct terminal valuation separately.
            board.step=299
            board.cash=[810.,417.]
            val=v._g4_score([board],1,env.configuration,None,None)
            self.assertEqual(val[0],-393.)
            self.assertLess(v._G4_WORK.nbytes,6*1024*1024)
        finally:
            v._CLOCK=old
            v._choose=original

    def test_opponent_adaptation_resets(self):
        v=self.v
        st,env=benchmark.new_game(1203342,300)
        obs=benchmark.observe(st,0,0)
        init=v._g4_weights(obs)
        obs['step']=1
        obs['players'][1][2]={'enemy':[64,7,'COLLECTOR']}
        v._G4_PREV=(0,[('enemy',[63,64,62]),('missing',[64,63,64])])
        after=v._g4_weights(obs)
        self.assertGreater(after[1],init[1])
        self.assertAlmostEqual(float(sum(after)),1.)
        obs['step']=0
        np.testing.assert_array_equal(v._g4_weights(obs),init)

    def test_forks(self):
        records=[json.loads(line) for line in gzip.open(self.folder/'v2-forks.jsonl.gz')]
        self.assertEqual(len(records),40)
        for g in records:
            for r in g['roots']:
                x,y=[b['steps'][0][0] for b in r['branches']]
                s=g['seat']
                self.assertEqual(x[1-s],y[1-s])
                self.assertNotEqual(x[s],y[s])
        sets={}
        for raw in gzip.open(self.folder/'features.jsonl.gz'):
            row=json.loads(raw)
            self.assertEqual(sets.setdefault(row['layout'],row['split']),row['split'])
        self.assertEqual(len(sets),20)

    def test_gate(self):
        rows=[dict(seat=i%2,margin=1,players=[dict(slow_steps=0)]*2) for i in range(16)]
        report=dict(rows=rows,summary=dict(excluded=0,games=16,wins=16,positive_pairs=8,mean_margin=2.))
        self.assertTrue(passed(report))
        report['summary']['excluded']=2
        self.assertFalse(passed(report))
        report['summary']['excluded']=0
        for row in rows[::2]:
            row['margin']=-1
        self.assertFalse(passed(report))


if __name__=='__main__':
    unittest.main()

"""Reproducibility and separation checks for both training and the shipped build."""
import json
import os
import tempfile
import unittest
from common6 import *
from delivery6 import build
from fit6 import readlogs, report
from official import layout
from leaders import describe
from tune import quantize, INITIAL
from model import GlobalNet, torch
import numpy as np

DATA=HERE/'evidence'


class Checks(unittest.TestCase):
    def test_origin(self):
        self.assertEqual(INITIAL,digest(DATA/'g4-float.npz'))
        self.assertEqual(quantize(DATA/'g4-float.npz',39),(PREV/'evidence/network.xz').read_bytes())
        self.assertNotEqual((DATA/'network.xz').read_bytes(),(PREV/'evidence/network.xz').read_bytes())

    def test_panel(self):
        rows=readlogs(DATA/'leader-games.jsonl.gz')
        all_rows=readlogs(DATA/'full-leader-games.jsonl.gz')
        self.assertEqual(len({r['layout'] for r in all_rows}),122)
        ranks=set()
        for group,prefix in ((rows,''),(all_rows,'full-')):
            results=json.loads((DATA/(prefix+'leaders.json')).read_text())
            from collections import Counter
            outer=[]
            for row in group:
                for s,k in enumerate(row['ranks']):
                    if k<=10:
                        ranks.add(k)
                        if row['ranks'][1-s]>10:
                            outer.append([Counter(row['metrics'][s]),Counter(row['metrics'][1-s])])
            self.assertEqual(results['outside'],describe(outer))
        self.assertEqual(ranks,set(range(1,11)))

    def test_data(self):
        data=json.loads((DATA/'transport.json').read_bytes())
        partitions=[{r['layout'] for r in data[s]} for s in ('train','valid','test')]
        self.assertEqual(len(set.union(*partitions)),sum(map(len,partitions)))
        self.assertEqual(len(data['train']),100)
        training=readlogs(DATA/'leader-games.jsonl.gz')
        self.assertEqual(partitions[0],{r['layout'] for r in training})
        self.assertEqual(data['network'],digest(DATA/'network.xz'))
        self.assertEqual(data['selected'],min(('fresh20','weighted','control'),
                       key=lambda k:data['validation'][k]['metric']))
        spec=json.loads((DATA/'schedule.json').read_text())
        self.assertEqual(len(set(spec['layouts'])),20)
        self.assertFalse(set(spec['layouts'])&set.union(*partitions))
        self.assertEqual(spec['baseline'],G4)

    def test_pairs(self):
        samples=readlogs(DATA/'features.jsonl.gz')
        self.assertEqual(len(samples),133)
        self.assertEqual(report(samples),json.loads((DATA/'calibration.json').read_text()))
        for name in ('forks','online-forks'):
            for pair in readlogs(DATA/(name+'.jsonl.gz')):
                a,b=pair['branches']
                seat=pair['seat']
                p,q=a['steps'][0][0],b['steps'][0][0]
                self.assertEqual(p[1-seat],q[1-seat])
                self.assertNotEqual(p[seat],q[seat])
        for game in readlogs(DATA/'online.jsonl.gz'):
            from forks6 import reset
            st,env=reset(game)
            self.assertEqual(layout(st[0].observation),game['layout_sha256'])

    def test_policy(self):
        baseline=Path(os.environ['G6_G4'])
        spec=json.loads((DATA/'schedule.json').read_text())
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'single.py'
            artifact=build(DATA,baseline,path)
            self.assertLess(artifact['bytes'],10_000_000)
            self.assertEqual(artifact,spec['candidate'])
            self.assertEqual(artifact['sha256'],json.loads((DATA/'memory.json').read_text())['sha256'])
            self.assertEqual(path.read_text().split('_G4_COEF=np.array(')[-1],
                             baseline.read_text().split('_G4_COEF=np.array(')[-1])
            module=benchmark.load_strategy('independent_g6',path,source=path.read_bytes())
            net=GlobalNet()
            net.load_state_dict(module._g4_unpack((DATA/'network.xz').read_bytes()))
            net.eval()
            x=np.random.default_rng(99).uniform(0,1,(8,56,15,15)).astype('f')
            with torch.inference_mode():
                pi,val=net(torch.from_numpy(x))
            a,b,c=module._G4.forward_batch(x)
            np.testing.assert_allclose(pi.reshape(8,8,225).numpy(),np.concatenate((a,b),1),atol=.0004)
            np.testing.assert_allclose(val.numpy(),c,atol=.0004)


if __name__=='__main__':
    unittest.main()

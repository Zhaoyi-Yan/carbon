"""Fixture tests are independent of the archived outcomes."""
from scoring import *
from types import SimpleNamespace
import unittest


class TestMixture(unittest.TestCase):
    def test_frozen(self):
        check()
        self.assertEqual(sha(POLICY),FROZEN)
        self.assertAlmostEqual(float(PRIOR.sum()),1.)

    def test_adaptation_and_forgetting(self):
        original=getattr(frozen,'M',None)
        frozen.M=SimpleNamespace(MOVE_TUP={0:(0,1,2,3,4)})
        try:
            filt=StyleFilter()
            x=np.zeros((8,5))
            x[2,1]=2.5
            x[3,2]=2.5
            for dest in [1]*6:
                filt.observe({'w':(0,x)},np.zeros((5,15,15)),{'w':(dest,0,'COLLECTOR')})
            p=filt.weights()
            self.assertGreater(p[2],p[3])
            for dest in [2]*12:
                filt.observe({'w':(0,x)},np.zeros((5,15,15)),{'w':(dest,0,'COLLECTOR')})
            q=filt.weights()
            self.assertGreater(q[3],q[2])
            self.assertTrue((q>=PRIOR*FLOOR).all())
            n=filt.observe({'w':(0,x)},np.zeros((5,15,15)),{})
            self.assertEqual(n,0)
            np.testing.assert_allclose(filt.weights(),(1-SWITCH)*q+SWITCH*PRIOR)
        finally:
            frozen.M=original

    def test_tail(self):
        self.assertEqual(lower_tail(np.arange(8),UNIFORM),.5)
        p=np.array([.10,.60,.30])
        v=np.array([-100.,0.,150.])
        self.assertAlmostEqual(lower_tail(v,p),-40.)
        self.assertLess(rank(v,p,True),rank(v,p,False))
        self.assertAlmostEqual(rank(v+80,p,True)-rank(v,p,True),80.)
        self.assertAlmostEqual(rank(v[::-1],p[::-1],True),rank(v,p,True))
        # A risky gain can be disfavored even when its mean exceeds the alternative.
        self.assertGreater(rank(v,p,False),20)
        self.assertLess(rank(v,p,True),20)

    def test_distribution(self):
        w=np.array([.3,.1,.1,.1,.1,.1,.1,.1])
        result=distribution([12,-1],[[12,-1]]*3+[[11,-1]]*5,w)
        self.assertEqual(result['cover'],2)
        self.assertAlmostEqual(result['brier'],.5)
        self.assertAlmostEqual(distribution([3],[[4]]*8,w)['brier'],2.)

    def test_stratification(self):
        v=explore('one',27)
        np.testing.assert_array_equal(v,explore('one',27))
        self.assertTrue(np.all(np.isfinite(v)))
        for x in v.T:
            self.assertEqual(len(set(x)),6)

    @unittest.skipUnless(len(sys.argv)==2 and sys.argv[1].endswith('.py'),'supply frozen policy file')
    def test_paired_paths(self):
        frozen.initialize(Path(sys.argv[1]))
        b=Book(23423)
        b.append([{next(iter(team[1])):'RECCOLLECTOR'} for team in b.frames[0]])
        for _ in range(9):
            b.append([{},{}])
        history=[view(b,j,0) for j in range(11)]
        u=next(iter(b.frames[-1][0][2]))
        choices=[{u:'UP'},{u:'LEFT'}]
        a=simulate(history,choices)
        b=simulate(history,choices[::-1])
        self.assertEqual(a['weights'],b['weights'])
        for p,q in zip(a['paths'],b['paths']):
            self.assertEqual(p['moves'],q['moves'])
            self.assertEqual(p['leaves'],q['leaves'][8:]+q['leaves'][:8])
        self.assertEqual(a['paths'][0]['leaves'][:2],a['paths'][1]['leaves'][:2])
        with self.assertRaises(AssertionError):
            belief([dict(h,full_carbon=[]) for h in history])


if __name__=='__main__':
    unittest.main(argv=sys.argv[:1])

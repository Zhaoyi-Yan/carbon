"""Prefix isolation, counterfactual symmetry, grouped metrics and decision signs."""
import unittest
from source import *
import predict
from run import windows
sys.path.insert(0,str(ROOT))
from score import summarize


class Integrity(unittest.TestCase):
    def test_mask(self):
        b = Book(23423)
        b.frames[0][0][2]['c'] = [20,0,'COLLECTOR']
        b.frames[0][1][2]['e'] = [21,0,'COLLECTOR']
        b.maps[0][0][20:22] = [13,87]
        b.maps[0][1][20:22] = [80,10]
        self.assertEqual(view(b,0,0)['carbon'][20:22], [13,0])
        self.assertEqual(view(b,0,1)['carbon'][20:22], [0,10])
        self.assertNotIn('full_carbon',view(b,0,0))

    def test_symmetry_group(self):
        x = np.arange(225,dtype=float).reshape(15,15)
        for i in range(4):
            y = np.rot90(x,i)
            self.assertEqual(full_layout(x),full_layout(y))
            self.assertEqual(full_layout(x),full_layout(y[::-1]))
        self.assertNotEqual(full_layout(x),full_layout(x+1))

    def test_selection(self):
        rows = []
        for k,p in enumerate(('x7','g6','g9','g12')):
            for n,y in enumerate((15,-10,0,-8)):
                rows.append(dict(panel=p,seed=k,seat=k%2,cash6=0,face=0,one=0,
                                 forward=1 if n!=3 else 0,realized_cash=0,hindsight=0,after20=y))
        row, = [r for r in summarize(rows) if r['method']=='forward' and r['panel']=='all']
        self.assertEqual(row['delta'],1.25)
        self.assertEqual((row['improved'],row['harmed'],row['changed']), (4,4,12))
        self.assertEqual((row['n'],row['maps'],row['abstain']), (16,4,4))

    def test_window_lengths(self):
        for n in (29,40,41,82,140,299):
            s = list(windows(dict(game=140,turns=n)))
            self.assertTrue(all(t+11<=n and t>=30 for t,i in s))

    @unittest.skipUnless(len(sys.argv)==2 and sys.argv[1].endswith('.py'), 'supply frozen policy')
    def test_invariant_to_arm_order(self):
        predict.initialize(Path(sys.argv[1]))
        b = Book(23423)
        base = [next(iter(team[1])) for team in b.frames[0]]
        b.append([{u:'RECCOLLECTOR'} for u in base])
        for _ in range(6):
            b.append([{},{}])
        h = [view(b,j,0) for j in range(8)]
        wid = next(iter(b.frames[-1][0][2]))
        arms = [{wid:'LEFT'},{wid:'RIGHT'}]
        p = predict.forecast(h,arms)
        q = predict.forecast(h,arms[::-1])
        for t in (1,6):
            np.testing.assert_allclose(p[t],q[t][::-1],atol=.001)


if __name__=='__main__':
    unittest.main(argv=sys.argv[:1])

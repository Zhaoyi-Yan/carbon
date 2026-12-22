import unittest
from economy import H, ground, predict, predict2, workers, trees, observed, visible
from replay import trace
from ledger import Book


def board():
    return [[80, {'a':64,'b':160}, {'c':[62,120,'COLLECTOR']}, {'t':[40,10]}],
            [80, {'d':70,'e':154}, {'p':[41,0,'PLANTER']}, {}]]


def sample(p, side=0, t=100):
    reports = [{'t':['w', 3.]}]*7
    return predict([p]*7, reports, [{q:15 for q in visible(p[side])}]*7, side, t)


class TestCash(unittest.TestCase):
    def test_seat_invariance_and_accounting(self):
        p = board()
        a, b = sample(p), sample(p[::-1], 1)
        for h, v, mirrored, bank in zip(H, a, b, predict2([p]*7)['final']):
            self.assertEqual(v, mirrored[::-1])
            for i, r in enumerate(v):
                self.assertAlmostEqual(r['bank'], sum(bank[2*i:2*i+2]))
                self.assertAlmostEqual(r['net'], r['bank']+r['fresh']+r['gross']-r['invest']-r['hire'])
                self.assertLessEqual(r['days'], h * len(p[i][2]))
                self.assertLessEqual(r['hire'] + r['invest'],
                                     p[i][0]+(1-1/h)*(.72*r['bank']+.75*r['gross'])+.0001)

    def test_no_vision_leak(self):
        p = board()
        noisy = {i: (100 if i != 62 else 7) for i in range(225)}
        self.assertEqual(observed([p]*7, [{'t':['c',4]}]*7, [noisy]*7, 0),
                         observed([p]*7, [{'t':['c',4]}]*7, [{62:7}]*7, 0))
        self.assertEqual(len(sample(p,t=296)), 1)

    def test_expiry_and_seizure(self):
        p = board()
        def lost():
            return trees([p]*7, {}, [], 5, 100)[2][0]
        danger = lost()
        self.assertGreater(danger,0)
        p[0][2]['c'][0] = 39
        self.assertLess(lost(), danger)
        p[0][3]['t'][1] = 50
        self.assertEqual(lost(), 0)
        self.assertEqual(trees([p]*7, {}, [], 5, 100)[0][0], 0)

    def test_drained_carbon_not_perpetual(self):
        p = board()
        p[1][2]['p'] = [41,90,'COLLECTOR']
        self.assertAlmostEqual(ground(p, {'t':['w',13.]})['t'], 3.)

    def test_escort_risk_and_too_far(self):
        p = board()
        p[0][2]['c'][0] = 61
        normal = workers([p]*7, 0, {61:100}, 3)
        self.assertEqual(normal[2],0)
        p[1][2]['p'] = [60,0,'COLLECTOR']
        danger = workers([p]*7, 0, {61:100}, 3)
        self.assertGreater(danger[0],normal[0])
        self.assertLess(danger[1],normal[1])

    def test_no_recount_after_recapture(self):
        flows = [{'c':('carry',1,'v',.9)}, {'v':('carry',0,'u',.9)}, {'u':('bank',0,None,1.)}]
        z = trace(flows,0,'c',0,120,[3])[3]
        self.assertTrue(z['lost'])
        self.assertAlmostEqual(sum(z['bank']),97.2)
        self.assertAlmostEqual(sum(z['tree']),22.8)
        b = Book.__new__(Book)
        b.frames, b.flows = [board()], flows
        self.assertAlmostEqual(b.old_receipts(0,[3])[3][0],97.2)


if __name__ == '__main__':
    unittest.main()

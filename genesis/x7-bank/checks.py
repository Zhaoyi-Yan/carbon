"""Synthetic accounting checks. No matches or policy calls."""
import unittest
from replay import transition,trace
from forecast import predict,centers,D,BOX

def teams(u=None,v=None,trees=None):
    return [[100,{'b':64,'c':160},u or {},trees or {}],[100,{'d':70,'e':154},v or {},{}]]

def unit(pos,amount):
    return [pos,amount,'COLLECTOR']

class Tests(unittest.TestCase):
    def test_delivered_even_on_enemy_contact(self):
        p=teams({'a':unit(63,100)},{'b':unit(65,0)})
        ledger=[0.]*4
        flow=transition(p,teams(),[{'a':'RIGHT'},{'b':'LEFT'}],centers(p),ledger)
        self.assertEqual(ledger,[100,0,0,0])
        self.assertEqual(trace([flow],0,'a',0,100,[1])[1]['bank'],ledger)

    def test_marks_survive_recapture_without_new_harvest(self):
        # A lost load is reduced by one enemy tree, then taken back and delivered.
        p=teams({'a':unit(60,100)},{'b':unit(62,2)})
        nextp=teams({}, {'b':unit(61,91.8)}, {'t':[45,3]})
        contact=transition(p,nextp,[{'a':'RIGHT'},{'b':'LEFT'}],centers(p),[0.]*4)
        rows=[contact,{'b':('carry',1,'b',1.)},{'b':('carry',0,'new',1.)},
              {'new':('bank',0,None,1.)}]
        end=trace(rows,0,'a',0,100,[1,3,4])
        self.assertTrue(end[4]['lost'])
        self.assertAlmostEqual(end[4]['tree'][0],10.)
        self.assertAlmostEqual(end[4]['bank'][0],90.)
        self.assertEqual(end[1]['carried'],end[3]['carried'])

    def test_tie(self):
        p=teams({'a':unit(45,70)},{'b':unit(47,70)})
        arc=transition(p,teams(),[{'a':'RIGHT'},{'b':'LEFT'}],centers(p),[0.]*4)
        self.assertEqual(arc['a'][0],'ground')
        self.assertEqual(arc['b'][0],'ground')

    def test_wrap_and_risk(self):
        self.assertEqual(D[0][224],2)
        self.assertIn(224,BOX[0])
        p=teams({'a':unit(62,70)},{'b':unit(78,0)})
        pred,_=predict([p]*3)
        self.assertEqual(pred['distance'][5],[70,0,0,0])
        self.assertLess(pred['route'][5][0],pred['intent'][5][0])
        p=teams({'a':unit(63,70)},{'b':unit(79,0)})
        pred,_=predict([p]*3)
        self.assertEqual(pred['route'][3],pred['intent'][3])

if __name__=='__main__':
    unittest.main()

"""Tiny state-only fixtures, including an attempted crossing of a hostile home."""
import unittest
from lanes import D,history_info,predict,control
from crossing import ring,avoid,predict2

def p(ours,theirs,tree=False):
    def crew(m):
        return {u:[x,z,'COLLECTOR'] for u,(x,z) in m.items()}
    return [[80,{'a':64,'b':160},crew(ours),{}],
            [80,{'c':70,'d':154},crew(theirs),{'t':(62,4)} if tree else {}]]

class TestLanes(unittest.TestCase):
    def test_cross(self):
        self.assertEqual(D[63][65],2)
        self.assertEqual(avoid(64,65)[63],4)
        self.assertGreater(control(67,140,64,{'x':(63,0)})[1],0)
        self.assertEqual(ring(67,140,64,{'x':(63,0)})[1],0)
        self.assertGreater(ring(67,140,64,{'x':(63,1)})[1],0)
        self.assertGreater(ring(67,140,64,{'x':(65,0)})[1],0)

    def test_contact(self):
        start=p({'us':(62,0),'car':(60,180)},{'blocker':(63,0)})
        after=p({'car':(61,180)},{})
        held,release=history_info([start,start,after],0,[64,160])
        self.assertEqual(release,{64})
        self.assertFalse(held)
        f,flags,_=predict([start]*7)
        self.assertTrue(flags[0]['pair'])
        self.assertGreater(f['exchange'][1][0],f['lane'][1][0])

    def test_loot(self):
        before=p({'u':(60,4)},{'v':(62,100)})
        after=p({'u':(61,93.6)},{},True)
        nextp=p({'u':(61,105.)},{},True)
        held,_=history_info([before,after,nextp],0,[64,160])
        self.assertAlmostEqual(held['u'],81.)
        plain=p({'u':(60,34)},{})
        self.assertEqual(history_info([before,before,plain],0,[64,160])[0],{})

    def test_protected_deposit(self):
        s=p({'u':(65,210)},{'v':(63,0)})
        y=predict2([s]*7)
        self.assertEqual(y['old'],y['final'])
        a=p({'u':(67,150)},{'v':(66,0),'w':(65,0)})
        f=predict2([a]*7)
        self.assertLess(f['final'][0][0],f['old'][0][0])
        self.assertEqual(f['final'][0][0],f['gates'][0][0])

    def test_team_symmetry(self):
        s=p({'u':(67,150),'v':(64,0)},{'w':(65,0),'z':(40,120)})
        a=predict2([s]*7)
        b=predict2([s[::-1]]*7)
        for name in a:
            for x,y in zip(a[name],b[name]):
                self.assertEqual(x,y[2:]+y[:2])

if __name__=='__main__':
    unittest.main()

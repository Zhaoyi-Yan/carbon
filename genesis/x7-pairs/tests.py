"""Run on frozen evidence only. Verify folds, checkpoints, antisymmetry and independence."""
import unittest
from common import *
from compare_pairs import probability
from paired import apply_head,features
from adapt import adapter
from simulate import init,rollout


def rows(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class Checks(unittest.TestCase):
    def test_grouping(self):
        roots=read(OUT/'roots.json')
        self.assertEqual(len(roots),235)
        split=read(BASE/'split.json')
        for key in ('layout','seed'):
            self.assertEqual(len({m[key] for m in roots}),len({(m[key],m['fold']) for m in roots}))
            self.assertFalse({m[key] for m in roots} & {m[key] for m in split})
            self.assertEqual(len({m[key] for m in split}),len({(m[key],m['part']) for m in split}))
        for f in range(5):
            v=read(OUT/'pair_fit.json')['folds'][f]
            masks=[('test',{f}),('validation',{(f+1)%5}),('train',set(range(5))-{f,(f+1)%5})]
            for stage,ids in masks:
                self.assertEqual(v[stage],sum(m['fold'] in ids for m in roots))

    def test_selection(self):
        check()
        heads=np.load(OUT/'heads.npz')
        x=np.load(OUT/'features.npz')['x'][:190,0]
        folds=np.array([r['fold'] for r in read(OUT/'roots.json')[:190]])
        curve=rows('pair_curve')
        for m in read(OUT/'pair_fit.json')['folds']:
            f=m['fold']
            vals=[float(z['validation']) for z in curve if int(z['fold'])==f]
            self.assertLessEqual(vals[m['selected']],min(vals)+.000002)
            tr=(folds!=f)&(folds!=(f+1)%5)
            expected=np.maximum(np.sqrt(np.mean(x[tr]**2,axis=0)),.001)
            np.testing.assert_allclose(expected,heads['scale'][f])
            if not m['selected']:
                self.assertTrue((heads['w'][f]==0).all())
        op=read(OUT/'opponent.json')
        self.assertEqual(op['selected'],int(min(rows('opponent_curve'),key=lambda z:float(z['validation_ce']))['epoch']))

    def test_swap(self):
        rng=np.random.default_rng(11)
        q=rng.normal(size=(4,2,2,8,2,4))
        z=rng.normal(size=(4,2,2,8,2,len(FIELDS)))
        a,x=features(z,q)
        b,y=features(z[:,:,::-1],q[:,:,::-1])
        f=np.load(OUT/'heads.npz')
        for s,w in zip(f['scale'],f['w']):
            np.testing.assert_allclose(apply_head(x,a,s,w),-apply_head(y,b,s,w))
        infer=adapter(OUT/'opponent.npz')
        raw=rng.normal(size=(12,5,37))
        np.testing.assert_allclose(infer(raw[:,::-1]),infer(raw)[:,::-1],atol=1e-5)

    def test_calibration(self):
        self.assertEqual(probability([-1,33],[[-1,33]]*8),(0.,2))
        self.assertEqual(probability([-1,33],[[1,9]]*8),(4.,0))
        self.assertEqual(probability([-1],[[-1]]*4+[[12]]*4)[0],.5)

    def test_old_scores(self):
        r=rows('paired')
        self.assertEqual(len(r),235)
        with (BASE/'transfer_pairs.csv').open() as f:
            for old,new in zip(csv.DictReader(f),r):
                for field in ('seed','seat','t','case','panel'):
                    self.assertEqual(old[field],new[field])
                self.assertAlmostEqual(float(old['after20']),float(new['actual']),places=4)
                self.assertAlmostEqual(float(old['nn_net14']),float(new['A']),delta=.005)
        self.assertEqual(len({int(z['seed']) for z in r[190:]}),9)

    @unittest.skipUnless(len(sys.argv)==2 and sys.argv[1].endswith('.py'),'pass frozen Kunlun file')
    def test_swap_simulation(self):
        init(Path(sys.argv[1]))
        b=Book(23423)
        b.append([{next(iter(team[1])):'RECCOLLECTOR'} for team in b.frames[0]])
        for _ in range(6):
            b.append([{},{}])
        h=[view(b,j,0) for j in range(8)]
        self.assertTrue(all('full_carbon' not in row for row in h))
        wid=next(iter(b.frames[-1][0][2]))
        arms=[{wid:'LEFT'},{wid:'RIGHT'}]
        _,p=rollout(h,arms)
        _,q=rollout(h,arms[::-1])
        for left,right in zip(p,q):
            self.assertEqual(left['moves'],right['moves'])
            self.assertEqual(left['leaves'],right['leaves'][8:]+right['leaves'][:8])


if __name__=='__main__':
    unittest.main(argv=sys.argv[:1])

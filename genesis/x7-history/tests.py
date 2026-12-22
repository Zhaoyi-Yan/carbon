"""Evidence checks with no policy files, model fitting or new gameplay."""
import unittest
import csv
from score import (np,OUT,roster,EVENTS,AMOUNTS,protocol,read,json,N,lookup,matches,grouped,estimates)
from history import change,history,board,WINDOWS,SEED


class Audit(unittest.TestCase):
    def test_visible(self):
        p = [75,{'a':0,'b':7},{'one':[1,85,'COLLECTOR'],'two':[8,0,'COLLECTOR']},{}]
        f = [120,{'c':14,'d':9},{'three':[10,50,'COLLECTOR']},{}]
        z = [160,p[1],{'one':[0,0,'COLLECTOR'],'new':[7,0,'COLLECTOR']},{'t':[5,1]}]
        counts = change([p,f],[z,f],0)
        self.assertEqual(counts[:4],[1,1,1,1])
        self.assertEqual(counts[5:7],[0,0])  # vanished light worker supplies no order
        self.assertEqual(counts[9:],[1,1])
        self.assertEqual(board([p,f],0,80),board([f,p],1,80))
        self.assertEqual(change([p,f],[z,f],0),change([f,p],[f,z],1))

    def test_boundaries(self):
        v = np.arange(52*11,dtype=float).reshape(52,11)%4
        t = 36
        def summarize(x):
            c = np.vstack([np.zeros(11),x.cumsum(axis=0)])
            return np.array([history(c[t-gap]-c[t-gap-h],h) for h,gap in WINDOWS])
        z = v.copy()
        z[t:] += 200
        np.testing.assert_array_equal(summarize(z),summarize(v))
        z[t-6:t] += 100
        np.testing.assert_array_equal(summarize(z)[-1],summarize(v)[-1])
        self.assertFalse(np.array_equal(summarize(z)[2],summarize(v)[2]))

    def test_no_identity_or_target_outcomes(self):
        # Two lookalike source games contain one of the target versions on opposite sides.
        m = {g:dict(versions=[2*g,2*g+1]) for g in range(N+2)}
        m[N+2] = dict(versions=[1,2])
        ids = np.column_stack([np.arange(N+3),np.ones((N+3,2),int)])
        values = np.zeros((N+2,8))
        values[:2] = 999
        values[2:] = 1
        p = lookup(m,ids,np.zeros((N+3,4)),np.zeros((N+3,6,8)),
                   values,np.arange(N+2),np.array([N+2]))
        np.testing.assert_allclose(p,1)
        order = matches(np.arange(2*N,dtype=float),np.repeat(np.arange(N),2),np.zeros(2*N,bool))
        np.testing.assert_array_equal(order,np.arange(0,2*N,2))

    def test_map_unit(self):
        ids,means = grouped(np.array([[[1]],[[3]],[[10]]]),[1,1,2])
        np.testing.assert_array_equal(means.flatten(),[2,10])
        self.assertEqual(means.mean(),6)

    def test_archive_split(self):
        self.assertEqual(read(OUT/'protocol.json'),json.loads(json.dumps(protocol())))
        with np.load(OUT/'samples.npz') as data:
            ids,x,h,y,w = (data[k] for k in ('idx','x','h','y','w'))
        ms = {m['game']:m for m in roster()}
        self.assertEqual(len(ids),len(set(map(tuple,ids))))
        self.assertTrue(all(30<=t<=ms[g]['turns']-6 for g,i,t in ids))
        self.assertEqual(h.shape,(len(ids),len(WINDOWS),8))
        self.assertEqual(y.shape,(len(ids),len(EVENTS)+len(AMOUNTS)))
        self.assertTrue(np.isin(y[:,:len(EVENTS)],[0,1]).all())
        self.assertTrue((y[:,len(EVENTS)]>=0).all())
        self.assertEqual(w.shape,(400,4,8))
        np.testing.assert_allclose(w.sum(axis=2),1.)
        for panel in [('public','check'),('extra',),('local',)]:
            group = [ms[g] for g,i,t in ids if ms[g]['split'] in panel]
            a = {m['seed'] for m in group}
            b = {m['layout'] for m in group}
            self.assertEqual(len({(m['seed'],m['layout']) for m in group}),len(b))
            self.assertEqual(len(a),len(b))

    def test_tables(self):
        with (OUT/'paired.csv').open() as f:
            r = list(csv.DictReader(f))
        for row in r:
            self.assertAlmostEqual(float(row['value'])-float(row['control']),float(row['delta']),places=6)
        for panel,expected in [('extra',400),('local',60),('paths',400)]:
            rows = [x for x in r if x['panel']==panel]
            self.assertEqual({int(x['maps']) for x in rows},{expected})
            self.assertTrue(all(float(x['lo'])<=float(x['hi']) for x in rows))


if __name__=='__main__':
    unittest.main()

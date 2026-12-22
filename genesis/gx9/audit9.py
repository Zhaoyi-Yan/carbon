"""Recompute the held-out statistics directly from the compressed, frozen trajectories."""
from fit9 import diagnostic, anchor, _x9_forward, np
from selfplay9 import HERE, Path, sys, hashlib, sha, read, gzip, json, save, PARTS
import io
import tempfile


def check(out,base):
    from build9 import build
    with tempfile.TemporaryDirectory() as tmp:
        assert build(base,out,Path(tmp)/'candidate.py')==read(out/'delivery.json')
    manifest = read(out/'manifest.json')
    counts = read(out/'counts.json')
    plan = read(out/'design.json')
    assert plan['inputs']==sha(out/'manifest.json')
    assert counts['design']==sha(out/'design.json')
    assert plan['code']==sha(HERE/'selfplay9.py')
    assert counts['roots']==sha(out/'roots.jsonl.gz')
    for key in ('layout','seed'):
        assert len({(m[key],m['part']) for m in manifest})==len({m[key] for m in manifest})
    with gzip.open(out/'roots.jsonl.gz') as f:
        roots = list(map(json.loads,f))
    union = set()
    for part in PARTS:
        file = out/(part+'.npy')
        if file.is_file():
            buf = file.read_bytes()
        else:
            buf = gzip.decompress((out/(part+'.npy.gz')).read_bytes())
        stats = counts['sets'][part]
        assert hashlib.sha256(buf).hexdigest()==stats['sha256']
        rows = np.load(io.BytesIO(buf),allow_pickle=False)
        groups = np.split(rows,np.flatnonzero(np.diff(rows[:,0]))+1)
        assert len(groups)==stats['roots'] and len(rows)==stats['rows']
        used = set()
        for g in groups:
            j = int(g[0,0])
            assert j not in union
            union.add(j)
            r = roots[j]
            used.add(r['game'])
            m = manifest[r['game']]
            assert m['part']==part and r['t'] in m['roots']
            assert (r['t']+g[:,1]<299).all()
            n,k = len(r['our']),len(r['foe'])
            assert n*k==len(r['final']) and (g[:,1]==1).sum()==n*k
            assert np.array_equal(g[:,6],np.tile(np.asarray(r['final'],'f'),len(g)//(n*k)))
            x = g[:,7:].reshape(-1,2,43)
            assert (299-r['t']-g[:,1:2]==x[:,:,0]).all()
        assert len(used)==stats['games']
        assert len({manifest[j]['layout'] for j in used})==stats['maps']
    assert len(union)==len(roots)
    fit = read(out/'fit.json')
    assert read(out/'fit-plan.json')['data']==sha(out/'counts.json')
    paired = anchor(rows)
    with np.load(out/'closeout.npz',allow_pickle=False) as w:
        z = _x9_forward(rows[:,7:].reshape(-1,2,43),w)
    for label,err in [('liquid',rows[:,5]-rows[:,6]),('corrected',rows[:,5]-rows[:,6]+z)]:
        delta = (err-err[paired])[rows[:,2]!=0]
        expected = fit['test'][label]
        np.testing.assert_allclose([abs(err).mean(),abs(delta).mean()],[expected['mae'],expected['paired']],atol=.001)
    for key,values in [('test_decisions',rows[:,5]+z),('liquid_only',rows[:,5])]:
        got = diagnostic(rows,values,roots,fit['gain'])
        for k in got:
            np.testing.assert_allclose(got[k],fit[key][k],atol=.001)
    print('Verified build, map isolation, outcomes, holdout errors and ranking checks.')


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))

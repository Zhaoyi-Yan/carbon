"""Cross-check the saved artifact format, split, gate and selected epoch, with no training."""
from source import *
from model import load_model
from samples import FIELDS


def verify():
    initial = read(OUT/'design-before-import-fix.json')
    original = (ROOT/'run.py').read_text().replace(
        '    sys.path.insert(0, str(ROOT))  # A legacy experiment also has a score.py\n','')
    assert digest(original)==initial['scripts']['run.py']
    initial['scripts']['run.py']=sha(ROOT/'run.py')
    assert initial==manifest()
    first = read(OUT/'decision-before-import-fix.json')
    assert first['inputs']['design.json']==sha(OUT/'design-before-import-fix.json')
    first['inputs']['design.json']=sha(OUT/'design.json')
    assert first==read(OUT/'decision.json')
    train = read(OUT/'train_plan.json')
    fit = read(OUT/'fit.json')
    assert fit['device'].startswith('mps') and train['fallback'] is False
    with (OUT/'epochs.csv').open() as stream:
        curve=list(csv.DictReader(stream))
    assert fit['best_epoch']==int(min(curve,key=lambda r:float(r['val_score']))['epoch'])
    assert fit['epochs']==len(curve)==min(fit['best_epoch']+train['patience'],train['epochs'])
    weights=OUT/'value.npz'
    assert fit['bytes']==weights.stat().st_size and fit['weights']==sha(weights)
    model,fn=load_model(weights,'cpu')
    assert sum(p.numel() for p in model.parameters())==fit['parameters']
    with np.load(weights) as z:
        a=np.random.default_rng(55).standard_normal((9,2,69)).astype(np.float32)*z['xsd']+z['xmu']
    pred=fn(a)
    assert pred.shape==(9,2,len(FIELDS))
    np.testing.assert_allclose(pred,fn(a[:,::-1])[:,::-1],atol=.001,rtol=.0001)
    np.testing.assert_allclose(pred[:,:,-1].sum(axis=1),np.ones(9),atol=1e-5)
    split=read(OUT/'split.json')
    seeds=set()
    for m in read(OUT/'samples.json'):
        members=[r for r in split if r['part']==m['part']]
        ids={(r['game'],r['seed'],t) for r in members for t in range(6,r['turns']-29,4)}
        with np.load(OUT/(m['part']+'-predictions.npz')) as z:
            assert len(ids)==len(z['game'])==m['positions']
            assert ids==set(zip(z['game'],z['seed'],z['t']))
            assert not seeds.intersection(z['seed'])
            seeds.update(z['seed'])
            assert z['y'].shape==z['pred'].shape==(len(ids),2,len(FIELDS))
            np.testing.assert_allclose(z['pred'][:,:,-1].sum(axis=1),1.,atol=1e-5)
            np.testing.assert_allclose(z['y'][:,:,-1].sum(axis=1),1.,atol=1e-5)
    print('Gate, grouping, target windows, frozen checkpoint and CPU inference verified.')


if __name__=='__main__':
    verify()

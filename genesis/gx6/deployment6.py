"""Check the actual shipped half weights on the same blind features used by the trainer."""
from fit6 import require_gpu, Value, predict, evaluate, DEVICE, PLAN
from source6 import *
import numpy as np


def check(out, path):
    require_gpu()
    info = read(out/'delivery.json')
    assert sha(path) == info['sha256']
    mod = benchmark.load_strategy('deployed6', path, source=path.read_bytes())
    raw = np.load(out/'cache/labels.npy')
    games = read(out/'manifest.json')
    ids = np.repeat(np.arange(len(games)),596)
    test = np.flatnonzero(np.array([row['split']=='test' for row in games])[ids])
    q = raw[test]
    gain = q[:,1:4] @ np.asarray(PLAN['gain_weights'])
    report = {}
    for n, net in zip(NETS, (mod._NET_ROLL,mod._NET_MAIN)):
        r = read(out/(n+'-training.json'))
        cache = np.load(out/'cache'/(n+'.npy'), mmap_mode='r')
        units = r['calibration']
        s = units['gain_scale']
        target = np.stack([.5+.5*np.sign(q[:,4]), np.tanh(q[:,4]/units['spread_scale']),
                           np.clip(gain/s,-5,5)],axis=1).astype('f4')
        new = predict(Value(net).to(DEVICE), cache, test)
        groups = {}
        for k, mask in [('all',np.ones(len(test),bool)), ('Yig', np.array([YIG in g['ids'] for g in games])[ids[test]]),
                        ('opening',test%298<100), ('middle',(test%298>=100)&(test%298<250)), ('closing',test%298>=250)]:
            t = evaluate(new[mask],target[mask],gain[mask],s)
            groups[k] = t
            assert abs(t['gain_mae']-r['test'][k]['after']['gain_mae']) < 1.
        report[n] = groups
    return dict(sha256=info['sha256'],games=len(set(ids[test])), states=len(test), model=report)


if __name__=='__main__':
    root=Path(sys.argv[1])
    d = check(root, root/'Genesis-X6.py')
    save(root/'deployed.json', d)
    print({k:v['all'] for k,v in d['model'].items()})

"""Apply an eight-array FP16 actor patch, leaving all executable lines unmodified."""
from plan11 import *
from core import make_parent,unpack,UPSTREAM
from train import KEYS
import ast, time, gzip, importlib, json

def base(m):
    assert sha(X10)==FROZEN
    line=next(q for q in X10.read_text().splitlines() if q.startswith('_V6_W = '))
    return m._v6rt.decode_weights(ast.literal_eval(line.split(' = ',1)[1]),'zlib'),line

def filename(label):
    return W/('yan-QQ-X11-'+label+'.py')

def materialize(label):
    pub=make_parent();w,old=base(pub)
    patch=E/(label+'.npz')
    assert sha(patch)==read(E/(label+'.json'))['patch']
    with np.load(patch) as delta:
        assert set(delta.files)==set(KEYS)
        for k,v in delta.items():
            assert w[k].shape==v.shape and v.dtype==w[k].dtype==np.float16 and np.isfinite(v).all()
            w[k]=v
    data=pub._v6rt.encode_weights(w,'zlib')
    new='_V6_W = '+repr(data)
    src=X10.read_text()
    intro=f'# Experimental X11-{label}. Frozen X10 parent. Original pure-network code by sketchain.\n# Source: {UPSTREAM}\n'
    cooked=intro+'\n'.join(src.replace(old,new).split('\n')[3:])
    assert src.count(old)==1 and cooked.count(new)==1
    assert cooked.split('_V6_SRC = {}',1)[1].replace(new,old)==src.split('_V6_SRC = {}',1)[1]
    def body(x):return [s for s in x.splitlines() if not s.startswith(('#','_V6_W = '))]
    assert body(cooked)==body(PARENT.read_text())
    file=filename(label)
    if file.exists():assert file.read_text()==cooked
    else:file.write_text(cooked)
    assert file.stat().st_size<10_000_000
    start=time.perf_counter()
    cand=benchmark.load_strategy('pure_X11_'+label,file)
    init=time.perf_counter()-start
    assert init<20 and cand._V6_SRC==pub._V6_SRC
    assert [t for t,fn in cand._V6_GUARD.tiers]==['placeholder','net']
    dec=pub._v6rt.decode_weights(data,'zlib')
    assert all(np.array_equal(v,dec[k]) for k,v in w.items())
    meta=dict(name=label,sha256=sha(file),size=file.stat().st_size,patch=sha(patch),
              parent=FROZEN,upstream=MODEL,builder=sha(Path(__file__)),executable_lines_unchanged=True)
    save(E/('release-'+label+'.json'),meta)
    return cand,init

def check(label):
    cand,init=materialize(label)
    # Freshly packaged candidate, masked states from a previous generation's game.
    path=GEN/'gx8/evidence/holdout.jsonl.gz'
    with gzip.open(path) as f:g=json.loads(f.readline())
    sim=importlib.import_module(cand._V6_ROOT+'.game.sim')
    s=sim.State.new_game(np.random.RandomState(g['seed']))
    times=[]
    for a,c in g['actions_and_post_cash'][:60]:
        obs=s.observation(0);t=time.perf_counter()
        act=cand.agent(obs,s.cfg.raw)
        times.append(time.perf_counter()-t)
        assert cand._V6_GUARD.stats[-1][2]=='net' and not cand._V6_GUARD.errors
        benchmark.validate_actions(act,obs['players'][0])
        s.advance(a);assert s.cash==c
    assert len(times)==60 and max(times)<1
    dest=E/('smoke-'+label+'.json')
    if not dest.exists():
        save(dest,dict(sha256=sha(filename(label)),seed=g['seed'],calls=len(times),init=init,max_sec=max(times),no_fallback=True))
if __name__=='__main__':
    for key in sys.argv[1:]:materialize(key)

"""Build a single-file candidate with X8-safe's original time limits and models."""
import base64
from selfplay9 import HERE, BASE, REV, TAG, Path, sys, read, save, sha
sys.path.insert(1,str(HERE.parent/'gx4'))
from bundle4 import inject


def build(parent,out,dest):
    assert sha(parent)==BASE
    data = read(out/'design.json')
    plan = read(out/'fit-plan.json')
    fit = read(out/'fit.json')
    assert data['features']==sha(HERE/'runtime9.py')
    assert data['baseline']==BASE and plan['inference']==sha(HERE/'outcome9.py')
    assert plan['script']==sha(HERE/'fit9.py') and fit['plan']==sha(out/'fit-plan.json')
    assert fit['device'].startswith('mps') and not fit['fallback']
    assert fit['weights']==sha(out/'closeout.npz')
    assert fit['gain']==max(fit['validation'],key=lambda m:m['mean'])['gain']
    assert fit['chosen_epoch']==min(fit['epochs'],key=lambda m:m['loss'])['epoch']
    payload = base64.b85encode((out/'closeout.npz').read_bytes()).decode('ascii')
    src = parent.read_text()
    runtime = (HERE/'runtime9.py').read_text()+'\n'+(HERE/'outcome9.py').read_text()
    src = inject(src,'class NeuralSearchAgentV10:',runtime+
                 f"\n_X9_GAIN={fit['gain']}\n_X9_COUNTS=[0]\n_X9_WEIGHTS=_x8_load('{payload}')\n\n")
    src = inject(src,'        cols=list(range(r));ids=list(range(n))',
                 '''        if rem_moves<=22 and deadline-time.perf_counter()>.055:
            _x9_rank(self,grid,raw,pid,d_my_b,d_op_b)
''')
    src = inject(src,'            sc,x,y=rank(mat,active,rivals,weights)',
                 '''            if rem_moves<=22 and deadline-time.perf_counter()>.040:
                _x9_rank(self,group,mat,pid,d_my_b,d_op_b)
''')
    src = inject(src,'    _X8_COUNTS[:]=[0,0]', '    _X9_COUNTS[0]=0\n')
    src = inject(src,'    _AGENT._x4_cache.clear()', "    _AGENT.last_stats['x9_leaves']=_X9_COUNTS[0]\n")
    src = ('# yan-QQ-X9 experiment. X8-safe plus a terminal-value residual learned from\n'
           '# simulated self-play forks. Gate at turn 277. Original credits below.\n'+src)
    raw = src.encode()
    compile(raw, str(dest), 'exec')
    assert len(raw)<10_000_000
    if dest.exists():
        assert dest.read_bytes()==raw
    else:
        dest.write_bytes(raw)
    return dict(tag=TAG,revision=REV,parent=BASE,sha256=sha(dest),bytes=len(raw),
                builder=sha(Path(__file__)),features=data['features'],inference=plan['inference'],
                weights=fit['weights'],fit=sha(out/'fit.json'),gain=fit['gain'])


if __name__=='__main__':
    src,folder,dst = map(Path,sys.argv[1:])
    info = build(src,folder,dst)
    save(folder/'delivery.json',info)
    print(info['bytes'],info['sha256'])

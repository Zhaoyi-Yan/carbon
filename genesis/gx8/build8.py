"""Bundle standalone X8 from the frozen E parent (or the public source) and our MPS weights."""
from pathlib import Path
import base64
import sys
import hashlib
import json

HERE = Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'gx4'))
from bundle4 import K,URL,eastern,once,inject
BASE = '826c0d82ea3da9c9eec1005b8bf44645606473d03c16dae07c0f566dc83e0aa2'


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def build(parent,folder,output):
    src=parent.read_text()
    if sha(parent)==K:
        src=eastern(src)
    assert hashlib.sha256(src.encode()).hexdigest()==BASE
    read=lambda name:json.loads((folder/name).read_bytes())
    trained=read('fit.json')
    weights=folder/'economy.npz'
    assert sha(weights)==trained['weights']
    assert trained['device'].startswith('mps') and not trained['fallback']
    assert trained['plan']==sha(folder/'fit-plan.json')
    assert read('data-plan.json')['features']==sha(HERE/'runtime8.py')
    runtime=(HERE/'runtime8.py').read_text()
    payload=base64.b85encode(weights.read_bytes()).decode('ascii')
    src=inject(src,'class NeuralSearchAgentV10:',runtime+"\n_X8_COUNTS=[0,0]\n_X8_WEIGHTS=_x8_load('"+payload+"')\n\n")
    src=inject(src,'        self.prev_obs = obs\n        known = self.tracker.known',
               '''        # Last two transitions, shared by every branch at this decision.
        older=getattr(self,'_x8_older',None)
        if not step or older is None or older['step']!=step-2:
            older=prev_o if prev_o is not None else obs
        context8=_x8_history(older['players'],obs['players'])
        self._x8_older=prev_o
''')
    src=inject(src,'        cols=list(range(r));ids=list(range(n))',
               '''        if deadline-time.perf_counter()>.055:
            _x8_rank(grid,raw,pid,context8)
''')
    src=inject(src,'            sc,x,y=rank(mat,active,rivals,weights)',
               '''            if deadline-time.perf_counter()>.037:
                _x8_rank(group,mat,pid,context8)
''')
    src=inject(src,'    _AGENT._x4_cache = {}','    _X8_COUNTS[:]=[0,0]\n')
    src=inject(src,'    _AGENT._x4_cache.clear()',"""    _AGENT.last_stats['x8_tables'],_AGENT.last_stats['x8_leaves']=_X8_COUNTS
""")
    notes = ('# yan-QQ-X8, paired team economic returns at 6, 10, 20 and 30 turns.\n'
             '# X4-E parent derived from KunlunCarbon2026, retaining original credits and weights.\n'
             '# Additional outcome labels from archived public Carbon games and our local games and forks.\n'
             '# https://github.com/JUZI1/carbon-league-replays\n')
    raw=(notes+src).encode()
    compile(raw,str(output),'exec')
    assert len(raw)<10_000_000
    if output.exists():
        assert raw==output.read_bytes()
    else:
        output.write_bytes(raw)
    return dict(sha256=sha(output),bytes=len(raw),base=BASE,original=K,source=URL,weights=sha(weights),
                runtime=sha(HERE/'runtime8.py'),builder=sha(Path(__file__)),fit=sha(folder/'fit.json'))


if __name__=='__main__':
    p,d,f=map(Path,sys.argv[1:])
    info=build(p,d,f)
    delivery=d/'delivery.json'
    if delivery.exists():
        assert json.loads(delivery.read_bytes())==info
    else:
        delivery.write_text(json.dumps(info,indent=2)+'\n')
    print(info['bytes'],info['sha256'])

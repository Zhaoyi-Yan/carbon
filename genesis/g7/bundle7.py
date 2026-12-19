"""Patch a verified G6 delivery, preserving all four base85 blobs byte-for-byte decoded."""
import base64
import re
import numpy as np
from common7 import *


def build(out,baseline,dest):
    frozen(baseline)
    assert baseline.resolve()!=dest.resolve()
    proof=json.loads((out/'prediction.json').read_bytes())
    assert proof['weights']==digest(out/'gru.npz')
    assert proof['manifest']==digest(out/'manifest.json')
    for part in ('valid','test'):
        allmoves=proof[part]['groups']['all']
        assert allmoves['G7']['nll']<min(allmoves[k]['nll'] for k in ('raw','calibrated','zero_gru'))
    with np.load(out/'gru.npz') as z:
        arrays=list(z.values())
    shapes=[v.shape for v in arrays]
    blob=b''.join(v.astype('<f2').tobytes() for v in arrays)
    enc=base64.b85encode(blob).decode('ascii')
    inject=(HERE/'opponent.py').read_text()+'\n'
    inject+=f"""
def _g7_load():
    a=np.frombuffer(base64.b85decode(b'{enc}'),'<f2').astype('f')
    shapes={shapes!r}
    return [p.reshape(s) for p,s in zip(np.split(a,np.cumsum([np.prod(v) for v in shapes])[:-1]),shapes)]
_G7PARAM=_g7_load()
"""
    inject+=(HERE/'search7.py').read_text()+'\n\n'
    src=baseline.read_text()
    # Only remove whitespace ignored by G6's own _g4_read.
    pat=r'(?ms)^(_W_B85(?:_\w+)? = """)(.*?)(""")'
    src,count=re.subn(pat,lambda m:m[1]+''.join(m[2].split())+m[3],src)
    assert count==4
    def patch(old,new):
        nonlocal src
        assert src.count(old)==1,old
        src=src.replace(old,new)
    patch('def _g4_weights(obs):',inject+'def _g4_weights(obs):')
    patch('    anchor=_choose(observation,','    _g7_root(observation,belief,known,logits)\n    anchor=_choose(observation,')
    patch('    distinct=[]\n    mass=[]','    weights=_g7_mass(predictions,weights)\n    distinct=[]\n    mass=[]')
    patch('    m=len(replies)\n    plans=[anchor]', '''    if near and len(replies)==1:
        replies.append(replies[0])
        weights=np.array([.82,.18])
    m=len(replies)
    plans=[anchor]''')
    patch('    voted=[]\n    best_time=', '    memories=[_G7MEM]*len(states)\n    voted=[]\n    best_time=')
    patch('def _g4_future(states,known,cfg,side,depth):','def _g4_future(states,known,cfg,side,depth,memories,m):')
    patch('    actions=[decode_actions(view,mv[j],rc[j],cfg) for j,view in enumerate(views)]', '''    probs=[]
    if depth<=3:
        for i in range(len(states)):
            j=2*i+1-side
            memories[i],prob=_g7_fork(memories[i],views[j],known,mv[j])
            probs.append(prob)
    actions=[decode_actions(view,mv[j],rc[j],cfg) for j,view in enumerate(views)]
    if m>1 and depth<=3:
        for i in range(m-1,len(states),m):
            j=2*i+1-side
            actions[j]=_g7_counter(states[i],side,actions[2*i+side],actions[j],probs[i])''')
    patch('values,actions=_g4_future(states,known,cfg,side,depth)',
          'values,actions=_g4_future(states,known,cfg,side,depth,memories,m)')
    patch('        states=[step_state(states[h],actions[2*h],',
          '        memories=[memories[h] for h in slots]\n        states=[step_state(states[h],actions[2*h],')
    src='# Genesis G7. Recurrent opponent prediction and branch-local adversarial replies.\n'+src
    raw=src.encode()
    assert len(raw)<10_000_000,len(raw)
    compile(raw,'Genesis-G7.py','exec')
    dest.write_bytes(raw)
    print(len(raw),digest(dest))


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))

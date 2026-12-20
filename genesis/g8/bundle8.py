"""Rebuild the three ablation files from the pinned G7 single file."""
import base64
import numpy as np
from common8 import *


def build(folder,previous,dest,mode='both'):
    parent(previous)
    assert mode in MODES[1:] and dest.resolve()!=previous.resolve()
    proof=json.loads((folder/'training.json').read_bytes())
    assert proof['model']==digest(folder/'risk.npz') and proof['parent']==G7
    assert proof['valid']['all']['G8']['weighted']<proof['valid']['all']['G7']['weighted']
    with np.load(folder/'risk.npz') as z:
        params=list(z.values())
    enc=base64.b85encode(b''.join(v.astype('<f2').tobytes() for v in params)).decode()
    shapes=[v.shape for v in params]
    runtime=(HERE8/'risk.py').read_text()+f"""
_G8_RISK={mode in ('risk','both')}
_G8_ROUTES={mode in ('routes','both')}
def _g8_unpack():
    a=np.frombuffer(base64.b85decode(b'{enc}'),'<f2').astype('f')
    shapes={shapes!r}
    return [p.reshape(s) for p,s in zip(np.split(a,np.cumsum([np.prod(v) for v in shapes])[:-1]),shapes)]
_G8PARAM=_g8_unpack()
"""
    runtime+=(HERE8/'search8.py').read_text()+'\n\n'
    src=previous.read_text()
    def edit(old,new):
        nonlocal src
        assert src.count(old)==1,old
        src=src.replace(old,new)
    edit('def _g4_weights(obs):',runtime+'def _g4_weights(obs):')
    edit('    _g7_root(observation,belief,known,logits)','''    original=logits[2].copy()
    _g7_root(observation,belief,known,logits)
    _g8_start(observation,original)''')
    edit('    options=_plans(board,side,blend_mv,','    _g8_rerank(board,side,blend_mv)\n    options=_plans(board,side,blend_mv,')
    edit('    if len(plans)==1:\n        return anchor','''    extra=_g8_reply(board,side,plans,weights,replies,blend_mv,lp)
    if extra is None:
        extra=_g8_cutoff(board,side,plans,replies,weights)
    if extra is not None:
        weights=extra
        m=len(replies)
        del plans[48//m:]
        del lp[48//m:]
    if len(plans)==1:
        return anchor
    offset=_g8_adjust(plans,weights,replies)''')
    edit('    order=[0]+sorted(range(1,len(plans)),key=lambda i:-first','    first=first+offset\n    order=[0]+sorted(range(1,len(plans)),key=lambda i:-first')
    edit('        score=_g4_combine(values,weights)','        score=_g4_combine(values,weights)+offset[keep]')
    edit('        final=_g4_combine(_state_values(states,side,cfg,start),weights)',
         '        final=_g4_combine(_state_values(states,side,cfg,start),weights)+offset[keep]')
    edit('    j=int(np.argmax(score))\n    if score[j]>threshold','    if depth==left:\n        score=score+offset[keep]\n    j=int(np.argmax(score))\n    if score[j]>threshold')
    edit('if q in occupied or q in forbidden or pr[j]<.025:',
         """if q in occupied or q in forbidden:
                continue
            if pr[j]<.025 and not (_G8_ROUTES and q in targets and targets[q][0]>=150 and k=='COLLECTOR' and b<=targets[q][0]):""")
    raw=('# Genesis G8. Cargo-weighted interception risk and shared counterfactual routes.\n'+src).encode()
    assert len(raw)<10_000_000,len(raw)
    compile(raw,'Genesis-G8.py','exec')
    dest.write_bytes(raw)
    return dict(sha256=digest(dest),bytes=len(raw))


if __name__=='__main__':
    folder,previous,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True,parents=True)
    variants={m:build(folder,previous,out/('Genesis-G8'+('' if m=='both' else '-'+m)+'.py'),m)
              for m in MODES[1:]}
    write(out/'variants.json',variants)
    print(variants)

"""Deterministic, standalone G5 builds. Opponent source is never an input."""
import base64
import hashlib
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def bundle(weights,output,training=False,protect=False):
    payload=base64.b85encode(weights.read_bytes()).decode('ascii')
    header='# Genesis G5.1. Random-init PPO self-play, then on-policy rewards against a frozen league.\n'
    if training:
        header='# Genesis G5.1. Stochastic self-play checkpoint for training only.\n'
    files=['core.py','infer.py']
    code=header+'\n'.join((HERE/name).read_text() for name in files)
    code+='\n_PACKED=(\n'+''.join('    b"'+payload[i:i+110]+'"\n' for i in range(0,len(payload),110))+')\n'
    code+='''with np.load(io.BytesIO(base64.b85decode(_PACKED)),allow_pickle=False) as _archive:
    PARAMS={k:_archive[k] for k in _archive.files}
del _PACKED
'''
    for name in (['trainee.py'] if training else ['simulate.py','expansion.py','search.py']):
        code+='\n'+((HERE.parent/'g5' if name=='simulate.py' else HERE)/name).read_text()
    if protect:
        assert not training
        hook='    _expand(both,belief,scores,t)'
        assert code.count(hook)==1
        code=code.replace(hook,hook+'\n    _protect(both,belief,scores,t)')
        code+='\n'+(HERE/'protection.py').read_text()
    raw=code.encode()
    compile(raw,str(output),'exec')
    if len(raw)>10_000_000:
        raise ValueError('Single-file limit exceeded')
    output.write_bytes(raw)
    return dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    print(bundle(Path(sys.argv[1]),Path(sys.argv[2]),protect='--protect' in sys.argv))

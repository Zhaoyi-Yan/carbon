"""Build a single-file submission with a new FP16 value ensemble member."""
from common10 import *
import base64,lzma

def export(base,folder,stage,dest):
    frozen(base)
    assert base.resolve()!=dest.resolve()
    with np.load(folder/f'value{stage}.npz') as f:
        tensors=[f[f'arr_{i}'].astype('<f2') for i in range(6)]
    raw=b''.join(a.tobytes() for a in tensors)
    payload=base64.b85encode(lzma.compress(raw)).decode()
    header=f'''_G10_RAW=np.frombuffer(lzma.decompress(base64.b85decode("{payload}")),dtype="<f2").astype(np.float32)
_G10_NET=(tuple(u.reshape(sh) for u,sh in zip(np.split(_G10_RAW,{np.cumsum([x.size for x in tensors]).tolist()[:-1]}),{[a.shape for a in tensors]})),)
del _G10_RAW
'''
    src=base.read_text()
    def patch(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    patch('def _asset_pair(s, cfg):',header+(HERE10/'terms.py').read_text()+'\n\ndef _asset_pair(s, cfg):')
    patch('        rows.append(f)\n    return rows','''        f+=_g10_terms(s,own,opp,homes[i],stems,trees,hostile,forest,left)
        rows.append(f)
    return rows''')
    patch('def _forecast(features, params):','def _g10_eval(features, params):')
    patch('def _project(raw, prior, remaining, alpha):','''def _forecast(features,params):
    x=np.asarray(features,dtype=np.float32)
    old=_g10_eval(x[:,:,:40],params)
    new=_g10_eval(x,_G10_NET)
    return np.concatenate((old,new),1)

def _g10_future(y):
    return y[:,0]*39.+y[:,1]*216.+y[:,2]*195.+y[:,3]*80.5

def _project(raw, prior, remaining, alpha):''')
    patch('    gate = np.clip((remaining-3.)/14.,0.,1.)','''    step=299-remaining
    weight=.53*min(1.,max(0.,(step-30)/55.),max(0.,(remaining-10)/45.))
    if weight:
        delta+=weight*np.clip(_g10_future(raw[:,7:])-delta,-200.,200.)
    gate = np.clip((remaining-3.)/14.,0.,1.)''')
    source=('# Genesis G10. New economic critic trained on public top-ten replays and league returns.\n'+src).encode()
    assert len(source)<10_000_000
    compile(source,str(dest),'exec')
    dest.write_bytes(source)
    return dict(stage=stage,bytes=len(source),sha256=digest(dest),raw=len(raw),encoded=len(payload))


if __name__=='__main__':
    print(export(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4])))

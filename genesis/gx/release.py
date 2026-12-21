"""Package after training. Choose quantization strictly by bytes, never by holdout."""
from pack import *
from compress import quantize
from model import GlobalNet
from train import dataset,score,torch
import subprocess

LIMITS=[39,35,31,27,23,19,17,15,14,13,12,11,10,9,8,7,6,5]

def release(out,base,name):
    f=out/name
    assert read(f/'trained.json')['float_sha']==digest(f/'float.npz')
    parts=template(base,name=='X3')
    available=10_000_000-sum(len(s.encode()) for s in parts)
    for lim in LIMITS:
        blob=quantize(f/'float.npz',lim)
        if len(blob)*(64/54 if name=='X3' else 1.25)>available:continue
        code=assemble(parts,name,blob)
        if len(code)<10_000_000:break
    else:raise ValueError('No quantization fits')
    (f/'network.xz').write_bytes(blob)
    path=f/f'Genesis-{name}.py'
    path.write_bytes(code)
    info=dict(**validate(base,code),network=digest(f/'network.xz'))
    locked(f/'delivery.json',info)
    module=benchmark.load_strategy('bundled_'+name,path,source=code)
    net=GlobalNet(*ARCH[name])
    net.load_state_dict(module._g4_unpack(blob))
    net.eval()
    test=dataset(f,'test')
    sample=test[0][::80].astype('float32')
    with torch.inference_mode():
        pi,val=net(torch.from_numpy(sample))
    mv,rc,value=module._G4.forward_batch(sample)
    error=max(float(np.max(np.abs(np.concatenate([mv,rc],1)-pi.numpy().reshape(len(sample),8,-1)))),
              float(np.max(np.abs(value-val.numpy()))))
    assert error<.001,error
    serialized=score(net,test,'cpu',64)
    # Compare the actual inference functions over the entire common test set.
    def deployed(x):
        a,b,c=module._G4.forward_batch(x.numpy())
        return torch.from_numpy(np.concatenate([a,b],axis=1).reshape(len(a),8,15,15)),torch.from_numpy(c)
    net.forward=deployed
    actual=score(net,test,'cpu',64)
    locked(f/'compression.json',dict(limit=lim,raw=len(blob),max_abs_error=error,
            quantized=serialized,deployed=actual,input_count=len(test[0])))
    del sys.modules['bundled_'+name]
    print(name,info['bytes'],lim,error,flush=True)

if __name__=='__main__':
    out,base=map(Path,sys.argv[1:3])
    torch.set_num_threads(1)
    assert all((out/n/'trained.json').exists() for n in ARCH)
    for name in ARCH:release(out,base,name)

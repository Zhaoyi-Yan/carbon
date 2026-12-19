"""Quantize convolution filters and check the exact CPU implementation on held-out data."""
import json
import lzma
from pathlib import Path
import sys
import math
import numpy as np
from common import HERE, runtime
from model import GlobalNet, torch
from train import score, dataset


def quantize(path,limit):
    meta=[]
    buf=bytearray()
    with np.load(path) as weights:
        for name in sorted(weights):
            if name.endswith('num_batches_tracked'):
                continue
            x=weights[name]
            small=x.ndim<2 or x.size<1024
            meta.append([name,x.shape,small])
            if small:
                buf.extend(x.astype('<f2').tobytes())
            else:
                x=x.reshape(len(x),-1)
                scale=np.maximum(np.max(np.abs(x),axis=1)/limit,1e-6).astype('<f2')
                q=np.clip(np.rint(x/scale[:,None]),-limit,limit).astype('i1')
                buf.extend(scale.tobytes())
                buf.extend(q.tobytes())
    hdr=json.dumps(meta,separators=(',',':')).encode()
    return lzma.compress(len(hdr).to_bytes(4,'little')+hdr+buf,preset=6)


def quant_eval(out,baseline):
    module=runtime(baseline)
    exec((HERE/'network.py').read_text(),module.__dict__)
    # Fixed size budget chosen before evaluating accuracy.
    for lim in (63,47,39,31,27,23,19,15):
        raw=quantize(out/'float.npz',lim)
        if len(raw)<=351000:
            break
    assert len(raw)<=351000
    (out/'network.xz').write_bytes(raw)
    native=module._G4Network(raw)
    net=GlobalNet()
    net.load_state_dict(module._g4_unpack(raw))
    net.eval()
    test=dataset(out,'test')
    sample=test[0][::80].astype('float32')
    with torch.inference_mode():
        pi,v=net(torch.from_numpy(sample))
    a,b,c=native.forward_batch(sample)
    error=max(float(np.max(np.abs(np.concatenate([a,b],1)-pi.numpy().reshape(len(a),8,-1)))),
              float(np.max(np.abs(c-v.numpy()))))
    assert error<.001,error
    # Evaluate serialized inference directly, not the training model.
    def forward(x):
        mv,rc,value=native.forward_batch(x.numpy())
        logits=np.concatenate([mv,rc],axis=1).reshape(len(mv),8,15,15)
        return torch.from_numpy(logits),torch.from_numpy(value)
    net.forward=forward
    report=dict(limit=lim,bytes=len(raw),max_abs_error=error,test=score(net,test,'cpu',64))
    (out/'compression.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    quant_eval(Path(sys.argv[1]),Path(sys.argv[2]))

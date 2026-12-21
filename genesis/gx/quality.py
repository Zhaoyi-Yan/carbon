"""Compare the actual CPU implementations on one fixed holdout, with no fitting."""
from shared import *
from train import dataset,score,torch
import numpy as np
from model import GlobalNet


def evaluate(out,base):
    check(base)
    torch.set_num_threads(1)
    d=dataset(out/'recent','test')
    report={}
    for name,path in [('G4',base)]+[(a,out/a/f'Genesis-{a}.py') for a in ARCH]:
        module=benchmark.load_strategy('test_'+name,path,source=path.read_bytes())
        def forward(x):
            a,b,c=module._G4.forward_batch(x.numpy())
            return torch.from_numpy(np.concatenate([a,b],axis=1).reshape(len(a),8,15,15)),torch.from_numpy(c)
        net=GlobalNet()
        net.forward=forward
        metrics=score(net,d,'cpu',64)
        if name in ARCH:
            assert metrics==read(out/name/'compression.json')['deployed']
        report[name]=dict(scores=metrics,sha256=digest(path),n=len(d[0]))
        del sys.modules['test_'+name]
    locked(out/'quality.json',report)


if __name__=='__main__':evaluate(*map(Path,sys.argv[1:3]))

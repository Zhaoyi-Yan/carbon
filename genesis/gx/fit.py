"""Run G4's exact objective, optimizer, augmentation and checkpoint rule on MPS."""
from shared import *
from functools import partial
import torch, numpy as np
import learn
from model import GlobalNet

def protocol(out,base):
    check(base)
    assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='0'
    assert torch.backends.mps.is_available()
    meta=dict(candidates=ARCH,g4=G4,tag=TAG,commit=REV,train_script=digest(PREV/'learn.py'),
              model=digest(PREV/'model.py'),optimizer='AdamW + OneCycleLR',seed=54127,epochs=12,
              data=digest(out/'manifest.json'),sources=digest(out/'sources.json'),torch=str(torch.__version__),
              device='mps',fallback=False,shared_logic=['selection','augmentation','search','calibration'],
              pick='worker_ce + 0.45*base_ce + 0.0003*value_mae30 on latest validation',
              size_max_exclusive=10000000)
    locked(out/'training-plan.json',meta)

def run(out,name):
    folder=out/name
    folder.mkdir(exist_ok=True)
    data=out/('recent' if name=='X1' else 'mixed')
    for split in ('train','valid','test'):
        for k in 'xyv':
            f=folder/(split+'-'+k+'.npy')
            if not f.exists():os.link(data/f.name,f)
            assert f.samefile(data/f.name)
    done=folder/'trained.json'
    if done.exists():
        assert read(done)['float_sha']==digest(folder/'float.npz')
        return
    # Adapt only the architecture factory, never load G4 weights.
    learn.GlobalNet=partial(GlobalNet,*ARCH[name])
    learn.train(folder,epochs=12)
    torch.mps.synchronize()
    report=read(folder/'training.json')
    assert report['device']=='mps' and len(report['valid'])==12
    assert report['parameters']==sum(p.numel() for p in GlobalNet(*ARCH[name]).parameters())
    locked(done,dict(float_sha=digest(folder/'float.npz'),trace=digest(folder/'training.json'),
          plan=digest(out/'training-plan.json'),name=name,counts=report['train']))
    torch.mps.empty_cache()

if __name__=='__main__':
    out,base=map(Path,sys.argv[1:3])
    protocol(out,base)
    if '--freeze' not in sys.argv:
        for name in ARCH:run(out,name)
        print('Finished three independent MPS training runs.')

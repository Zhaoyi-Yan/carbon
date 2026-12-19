"""Supervised MPS fine-tuning, initialized from the exact pre-quantization G4."""
import math
import time
from common6 import *
from compress import quantize
from model import GlobalNet, torch
from train import score, dataset, batch, np
import torch.nn.functional as F

INITIAL='77607be924592d40986de1ff6d808440aa0e94a95c048f72d5c91c5d29056db5'
SEED=642153


def load_g4(out):
    start=out/'g4-float.npz'
    assert digest(start)==INITIAL
    assert quantize(start,39)==(PREV/'evidence/network.xz').read_bytes()
    net=GlobalNet()
    with np.load(start,allow_pickle=False) as w:
        net.load_state_dict({k:torch.from_numpy(w[k]) for k in w})
    return net


def metric(stats):
    short,medium,end=stats['value_mae']
    return stats['worker_ce']+.45*stats['base_ce']+.055*(short/160+medium/300+end/850)


def run(out,baseline):
    assert torch.backends.mps.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    device='mps'
    rng=np.random.default_rng(SEED)
    train,valid,test=[dataset(out,k) for k in ('train','valid','test')]
    model=load_g4(out).to(device)
    assert all(p.device.type=='mps' for p in model.parameters())
    bs=192
    report=dict(seed=SEED,g4_float=INITIAL,device=str(next(model.parameters()).device),
                torch=str(torch.__version__),batch=bs,counts=[len(a[0]) for a in (train,valid,test)],
                before=score(model,valid,device,bs),epochs=[])
    manifest=json.loads((out/'manifest.json').read_text())
    ranks=np.repeat([k for row in manifest if row['split']=='train' for k in row['ranks'] if k],299)
    assert len(ranks)==len(train[0])
    # Give the top five a little extra weight without dropping any training seats.
    extra=np.flatnonzero(ranks<=5)
    opt=torch.optim.AdamW(model.parameters(),lr=.00032,weight_decay=.0003)
    rounds=5
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,rounds*math.ceil((len(train[0])+len(extra))/bs),
                                                     eta_min=.000025)
    best=float('inf')
    for ep in range(rounds):
        started=time.monotonic()
        model.train()
        order=rng.permutation(np.r_[np.arange(len(train[0])),extra])
        for j in range(0,len(order),bs):
            x,y,v=batch(train,order[j:j+bs],device,int(rng.integers(4)),rng.random()<.5)
            x[::2,36:44]=0
            pi,pred=model(x)
            loss=(F.cross_entropy(pi[:,:5],y[:,0],ignore_index=-1)+
                  .45*F.cross_entropy(pi[:,5:],y[:,1],ignore_index=-1)+
                  .56*F.smooth_l1_loss(pred,v))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        stats=score(model,valid,device,bs)
        key=metric(stats)
        assert math.isfinite(key)
        report['epochs'].append(dict(seconds=time.monotonic()-started,metric=key,**stats))
        if key<best:
            best=key
            report['selected']=ep+1
            np.savez(out/'float.npz',**{k:v.cpu().numpy() for k,v in model.state_dict().items()})
    # Reserve headroom for the calibrated ranker. Quantize independently per filter.
    for limit in (47,43,41,39,37,35,31,27):
        raw=quantize(out/'float.npz',limit)
        if len(raw)<360000:
            break
    assert len(raw)<360000
    (out/'network.xz').write_bytes(raw)
    report.update(network=digest(out/'network.xz'),limit=limit,compressed=len(raw),
                  bonus_top5=len(extra))
    base=frozen(baseline)
    for name,policy in [('g4',base._G4),('g6',base._G4Network(raw))]:
        net=GlobalNet()
        def forward(x):
            a,b,c=policy.forward_batch(x.numpy())
            return torch.from_numpy(np.concatenate((a,b),1).reshape(-1,8,15,15)),torch.from_numpy(c)
        net.forward=forward
        report[name+'_test']=score(net,test,'cpu',96)
    write(out/'training.json',report)
    print(report['counts'],report['selected'],report['g4_test'],report['g6_test'])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

"""Same-map, same-size CPU and Apple GPU timings after warm-up."""
import json
from pathlib import Path
import sys
import time
from statistics import median
from learn import initialize, Buffer, Kernel, make, play, update, torch, np


def run(folder):
    boards=make(range(637000000,637000096))
    kernel=Kernel(folder)
    buf=Buffer(192,50)
    # Reset parameters and optimizer for each device. Pre-create maps before
    # timing. Different float kernels can eventually lead to different actions.
    models={}
    for device in ('cpu','mps'):
        model=initialize(637011,device)
        opt=torch.optim.Adam([dict(params=model.actor.parameters(),lr=.00032),
                              dict(params=model.critic.parameters(),lr=.00085)])
        models[device]=(model,opt)
    rows=[]
    for i in range(7):
        for device in (('cpu','mps') if i%2==0 else ('mps','cpu')):
            model,opt=models[device]
            torch.set_num_threads(3 if device=='cpu' else 1)
            torch.manual_seed(637312+i)
            rng=np.random.default_rng(637512+i)
            def sync():
                if device=='mps':
                    torch.mps.synchronize()
                return time.perf_counter()
            start=sync()
            play(kernel,model,boards,buf,rng,1.)
            split=sync()
            stats=update(model,opt,buf,1.,epochs=3,batch=1024)
            end=sync()
            rows.append(dict(device=device,round=i,steps=int(buf.alive.sum()/2),
                             rollout=split-start,ppo=end-split,total=end-start))
    med={}
    for device in models:
        med[device]={key:round(median(r[key] for r in rows if r['round'] and r['device']==device),4)
                     for key in ('rollout','ppo','total')}
    print(med)
    (folder/'speed.json').write_text(json.dumps(dict(median=med,runs=rows),indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))

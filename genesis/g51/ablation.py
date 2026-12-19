"""Check that the learned policy improves over initialization with search disabled."""
import sys
from pathlib import Path
import json
from environment import Kernel,make,public,observe_batch
from learn import load,torch
from core import Memory,encode,select,twin,np


@torch.inference_mode()
def compare(folder):
    torch.set_num_threads(3)
    seeds=list(range(633200000,633200096))
    kernel=Kernel(folder)
    boards=make(seeds)
    initial=load(folder/'random.npz')
    final=load(folder/'policy.npz')
    stats=[]
    for seat in (0,1):
        n=len(seeds)
        states=boards.copy()
        mem=Memory(2*n)
        for t in range(299):
            b=twin(public(states))
            seen=mem.see(b,observe_batch(states,b),t)
            f,p,g=encode(b,seen,t)
            for side,model in enumerate([initial,final] if seat else [final,initial]):
                rows=slice(n*side,n*(side+1))
                p[rows]+=model.scores(torch.from_numpy(f[rows]),torch.from_numpy(g[rows])).numpy()
            acts,_=select(b,p)
            mem.remember(b)
            kernel.advance(states,np.stack(np.split(acts,2),axis=1))
            if t==49:
                cash50=states['cash'].copy()
                tree50=public(states)[-1].copy()
        for i,seed in enumerate(seeds):
            stats.append(dict(seed=seed,seat=seat,cash50=round(float(cash50[i,seat]-cash50[i,1-seat]),2),
                  trees50=int(np.sign(tree50[i]).sum())*(1-2*seat),margin=round(float(states[i]['cash'][seat]-
                  states[i]['cash'][1-seat]),2),turns=int(states[i]['turn']),done=int(states[i]['done'])))
    good={x['seed'] for x in stats if not x['done']} - {x['seed'] for x in stats if x['done']}
    margins=[x['margin'] for x in stats if x['seed'] in good]
    report=dict(wins=sum(v>0 for v in margins),games=len(margins),mean=float(np.mean(margins)),rows=stats)
    print('Ablation',report['wins'],len(margins),report['mean'])
    (folder/'ablation.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    compare(Path(sys.argv[1]))

"""Matched G4 fine-tunes on 100 top-ten seats, varying only the loss weights."""
from common6 import *
from tune import load_g4, quantize, SEED
from train import dataset, batch, np, torch, F
import time


def group(out,old,folder,split):
    ranks={a['id']:a['rank'] for a in json.loads((out/'panel.json').read_text())['panel']}
    blocks=[]
    seats=[]
    for feature,src,manifest in ((old,folder,ROOT/'experiments/orbit-v2/manifest.json'),
                                 (out,out/'early',out/'manifest.json')):
        index={r['file']:r for r in json.loads((src/'index.json').read_text())}
        offset=0
        idx=[]
        for row in json.loads(manifest.read_text()):
            if row['split']!=split:
                continue
            item=index[row['file']]
            for i,k in enumerate(row['ranks']):
                if k is None:
                    continue
                rank=ranks.get(item['strategies'][item['order'][i]]['id'],99)
                if rank<=10:
                    seats.append(dict(rank=rank,file=row['file'],seat=i,layout=row['layout']))
                    idx.extend(range(offset,offset+299))
                offset+=299
        data=dataset(feature,split)
        assert len(data[0])==offset
        blocks.append([arr[idx] for arr in data])
    return tuple(np.concatenate(pair) for pair in zip(*blocks)),seats


def masks(x):
    # G4 planes 9 and 44 are own load/200 and step/300.
    cargo=x[:,9]>=.3499
    late=x[:,44]>=.833
    return cargo,late


@torch.no_grad()
def evaluate(model,data,native=False):
    totals=np.zeros((5,3))
    value=np.zeros(3)
    if not native:
        model.eval()
    for j in range(0,len(data[0]),128):
        x,y,v=batch(data,np.arange(j,min(j+128,len(data[0]))),'cpu' if native else 'mps')
        if native:
            m,r,c=model.forward_batch(x.numpy())
            pi=torch.from_numpy(np.concatenate((m,r),1).reshape(-1,8,15,15))
            p=torch.from_numpy(c)
        else:
            pi,p=model(x)
        cargo,late=masks(x)
        worker=y[:,0]>=0
        choices=(worker,worker&cargo,worker&late,worker&cargo&late,y[:,1]>=0)
        for i,valid in enumerate(choices):
            scores,label=(pi[:,:5],y[:,0]) if i<4 else (pi[:,5:],y[:,1])
            ce=F.cross_entropy(scores,label,ignore_index=-1,reduction='none')
            totals[i]+=[(ce*valid).sum().item(),((scores.argmax(1)==label)&valid).sum().item(),valid.sum().item()]
        value+=(p-v).abs().sum(0).cpu().numpy()
    fields=('all','loaded','last49','loaded_late','base')
    result={key:dict(ce=a/n,acc=b/n,n=int(n)) for key,(a,b,n) in zip(fields,totals)}
    result['value_mae']=(value*[160,300,850]/len(data[0])).tolist()
    result['metric']=sum(result[name]['ce']*w for name,w in zip(fields,(.5,.2,.15,.15,.35)))+sum(
        a/b for a,b in zip(result['value_mae'],(160,300,850)))*.035
    return result


def train_model(out,tr,va,weighted):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    net=load_g4(out).to('mps')
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00023,weight_decay=.0003)
    size=192
    epochs=4
    rate=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs*((len(tr[0])+size-1)//size),
                                                     eta_min=.00002)
    history=[]
    best=float('inf')
    stem='weighted' if weighted else 'control'
    for ep in range(epochs):
        start=time.monotonic()
        net.train()
        order=rng.permutation(len(tr[0]))
        for j in range(0,len(order),size):
            x,y,v=batch(tr,order[j:j+size],'mps',int(rng.integers(4)),rng.random()<.5)
            x[::2,36:44]=0
            pi,pred=net(x)
            cargo,late=masks(x)
            w=(y[:,0]>=0).float()
            if weighted:
                w=w*(1.+.85*cargo+.55*late+.6*(cargo&late))
            ce=F.cross_entropy(pi[:,:5],y[:,0],ignore_index=-1,reduction='none')
            loss=(w*ce).sum()/w.sum().clamp_min(1.)
            loss+=.45*F.cross_entropy(pi[:,5:],y[:,1],ignore_index=-1)+.55*F.smooth_l1_loss(pred,v)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            rate.step()
        valid=evaluate(net,va)
        history.append(dict(epoch=ep+1,seconds=time.monotonic()-start,**valid))
        if valid['metric']<best:
            best=valid['metric']
            np.savez(out/(stem+'.npz'),**{k:t.cpu().numpy() for k,t in net.state_dict().items()})
    raw=quantize(out/(stem+'.npz'),39)
    assert len(raw)<360000
    (out/(stem+'.xz')).write_bytes(raw)
    return history


def run(out,old,folder,baseline):
    torch.set_num_threads(2)
    assert torch.backends.mps.is_available()
    tr,train=group(out,old,folder,'train')
    va,valid=group(out,old,folder,'valid')
    assert len(train)==100 and len(valid)==13
    v=frozen(baseline)
    models={'g4':v._G4,'fresh20':v._G4Network((out/'fresh20.xz').read_bytes())}
    result=dict(device='mps',seed=SEED,train=train,valid=valid)
    for name in ('control','weighted'):
        result[name]=train_model(out,tr,va,name=='weighted')
        models[name]=v._G4Network((out/(name+'.xz')).read_bytes())
    # Choose only on the validation maps and the actual CPU quantized implementation.
    stats={name:evaluate(model,va,True) for name,model in models.items()}
    label=min(('control','weighted','fresh20'),key=lambda k:stats[k]['metric'])
    (out/'network.xz').write_bytes((out/(label+'.xz')).read_bytes())
    te,test=group(out,old,folder,'test')
    groups=[{q['layout'] for q in s} for s in (train,valid,test)]
    assert sum(map(len,groups))==len(set.union(*groups))
    result.update(selected=label,validation=stats,test=test,network=digest(out/'network.xz'),
                  evaluation={name:evaluate(model,te,True) for name,model in models.items()})
    write(out/'transport.json',result)
    print(label,{k:round(m['metric'],5) for k,m in stats.items()})


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

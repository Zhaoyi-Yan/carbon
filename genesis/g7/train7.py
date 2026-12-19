"""Offline MPS truncated BPTT. Never use the holdout for checkpoint selection."""
import os
import time
from common7 import *
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LENGTH=23
SEED=724091
BATCH=64
EPOCHS=22
SCALE=.72


class Model(nn.Module):
    def __init__(self,k=32):
        super().__init__()
        self.gru=nn.GRUCell(22,16)
        self.head=nn.Sequential(nn.Linear(k+32,48),nn.SiLU(),nn.Linear(48,20),nn.SiLU(),nn.Linear(20,1))

    def forward(self,f,x,slots,prior,reset=False):
        # Each worker gathers just its own previous hidden state after death/recruitment.
        # The last GRU row instead processes the whole team's visible statistics.
        B,T=x.shape[:2]
        h=x.new_zeros((B,11,16))
        gate=F.linear(x,self.gru.weight_ih,self.gru.bias_ih)
        sequence=[]
        for a,link in zip(gate.unbind(1),slots.unbind(1)):
            old=h*0 if reset else torch.bmm(link,h)
            r,z,n=a.chunk(3,-1)
            rr,zz,nn_=F.linear(old,self.gru.weight_hh,self.gru.bias_hh).chunk(3,-1)
            candidate=(n+(r+rr).sigmoid()*nn_).tanh()
            h=candidate+(z+zz).sigmoid()*(old-candidate)
            sequence.append(h)
        h=torch.stack(sequence,1)
        context=torch.cat([h[:,:,:10],h[:,:,10:].expand(-1,-1,10,-1)],-1)
        inp=torch.cat([f,context.unsqueeze(-2).expand(-1,-1,-1,5,-1)],-1)
        return SCALE*prior+self.head(inp).squeeze(-1)


def data(folder,split,device):
    rows=json.loads((folder/'manifest.json').read_text())
    idx=[r['index'] for r in rows if r['split']==split]
    with np.load(folder/'input.npz') as raw:
        arrays=[raw[k][idx] for k in ('f','x','slots','prior','y')]
    arrays[2]=np.eye(12,dtype=np.float32)[arrays[2]][...,:11]
    arrays[-1]=arrays[-1].astype('int64')
    return [torch.tensor(a if i==4 else a.astype(np.float32),device=device) for i,a in enumerate(arrays)]


def loss(pred,y):
    return F.cross_entropy(pred.flatten(0,-2),y.flatten(),ignore_index=-1)


def save(out,model):
    cell=model.gru
    tensors=[cell.weight_ih,cell.bias_ih,cell.weight_hh,cell.bias_hh,*model.head.parameters()]
    np.savez(out/'gru.npz',*[v.detach().cpu().numpy().astype('<f2') for v in tensors])


def train(out):
    assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK','0')=='0'
    assert torch.backends.mps.is_available(),'This training protocol requires an Apple GPU'
    torch.manual_seed(SEED)
    device=torch.device('mps')
    train_data=data(out,'train',device)
    valid=data(out,'valid',device)
    chunks=[a.reshape(-1,LENGTH,*a.shape[2:]) for a in train_data]
    model=Model(chunks[0].shape[-1]).to(device)
    base=model.gru.weight_hh.detach().clone()
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.0008)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00065)
    log=[]
    best=float('inf')
    start=time.monotonic()
    for epoch in range(EPOCHS):
        model.train()
        permutation=torch.randperm(len(chunks[0])).to(device)
        for idx in permutation.split(BATCH):
            *parts,y=[a.index_select(0,idx) for a in chunks]
            opt.zero_grad(set_to_none=True)
            cost=loss(model(*parts),y)
            cost.backward()
            assert model.gru.weight_hh.grad.device.type=='mps'
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            score=loss(model(*valid[:-1]),valid[-1]).item()
        log.append(score)
        if score<best:
            save(out,model)
            best=score
    diff=float((model.gru.weight_hh.detach()-base).norm().item())
    assert diff>0 and np.isfinite(log).all()
    record=dict(baseline=G6,torch=torch.__version__,device=str(model.gru.weight_hh.device),
                fallback=False,recurrent_grad_device=str(model.gru.weight_hh.grad.device),
                recurrent_change_l2=diff,params=sum(v.numel() for v in model.parameters()),
                seed=SEED,chunk=LENGTH,batch=BATCH,epochs=EPOCHS,scale=SCALE,
                valid_loss=log,best_epoch=log.index(best)+1,seconds=time.monotonic()-start,
                manifest=digest(out/'manifest.json'),weights=digest(out/'gru.npz'))
    write(out/'training.json',record)
    print(record)


if __name__=='__main__':
    out=Path(sys.argv[1])
    if '--check' in sys.argv:
        torch.manual_seed(SEED)
        m=Model().to('mps')
        f=torch.randn(4,23,10,5,32,device='mps')
        y=m(f,torch.randn(4,23,11,22,device='mps'),torch.eye(11,device='mps').expand(4,23,11,11),
            torch.zeros_like(f[...,0]))
        loss(y,torch.zeros_like(y[...,0],dtype=torch.int64)).backward()
        print(y.shape,m.gru.weight_hh.grad.norm())
    else:
        train(out)

"""GPU value improvement with paired Monte Carlo returns. Select by validation only."""
import os
import time
from selfplay9 import HERE, BASE, Path, sys, read, sha, save, gzip, json, np
from outcome9 import _x9_forward, _x9_shift

SEED = 917231
EPOCHS = 32
BATCH = 512
GAINS = [.08,.18,.32]


def anchor(rows):
    # Same origin, simulated depth, initial opponent response and future policy.
    _, first, labels = np.unique(rows[:,[0,1,3]],axis=0,return_index=True,return_inverse=True)
    idx = first[labels.ravel()]
    assert np.all(rows[idx,2]==0)
    return idx


def diagnostic(rows, estimates, roots, gain):
    # One-ply slate diagnostic, not the complete adaptive search.
    ixs = np.where(rows[:,1]==1)[0]
    groups = np.split(ixs,np.flatnonzero(np.diff(rows[ixs,0]))+1)
    data = []
    for ix in groups:
        record = roots[int(rows[ix[0],0])]
        p = np.asarray(record['p'])
        p /= p.sum()
        mat = np.asarray(record['raw'])
        w = np.asarray(record['weights'])[:,None]
        truth = rows[ix,6].reshape(mat.shape) @ p
        old = (mat+w) @ p
        change = _x9_shift(estimates[ix].reshape(mat.shape),abs(mat)<8)
        a = old.argmax()
        b = (old+gain*(change@p)).argmax()
        data.append([a!=b,truth[b]-truth[a],truth.max()-truth[a],truth.max()-truth[b]])
    z = np.asarray(data)
    return dict(roots=len(z),changed=int(z[:,0].sum()),better=int((z[:,1]>.01).sum()),
                worse=int((z[:,1]<-.01).sum()),mean=float(z[:,1].mean()),
                before_regret=float(z[:,2].mean()),after_regret=float(z[:,3].mean()))


def train(folder):
    import torch
    from torch import nn
    from torch.nn import functional as F
    assert __debug__ and torch.backends.mps.is_available()
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device('mps')
    start = time.monotonic()
    design, counts = read(folder/'design.json'), read(folder/'counts.json')
    assert design['baseline']==BASE and design['features']==sha(HERE/'runtime9.py')
    assert design['code']==sha(HERE/'selfplay9.py') and counts['design']==sha(folder/'design.json')
    assert counts['roots']==sha(folder/'roots.jsonl.gz')
    save(folder/'fit-plan.json',dict(data=sha(folder/'counts.json'),script=sha(Path(__file__)),
         inference=sha(HERE/'outcome9.py'),device='mps',fallback=False,torch=torch.__version__,
         seed=SEED,epochs=EPOCHS,batch=BATCH,gains=GAINS,loss='Huber on residual and 1.5 times paired residual Huber',
         selection='min validation MAE + paired MAE. Choose gain by mean validation one-ply improvement; '
                   'ties favor smaller gain. If validation is negative, retain experimental status. '
                   'Evaluate once on separate maps. No online submission.'))
    with gzip.open(folder/'roots.jsonl.gz') as f:
        roots = list(map(json.loads,f))

    def load(part):
        path = folder/(part+'.npy')
        assert counts['sets'][part]['sha256']==sha(path)
        arr = np.load(path,allow_pickle=False)
        return arr, arr[:,7:].reshape(-1,2,43), anchor(arr)

    rows, x, match = load('train')
    mean = x.mean(axis=(0,1),dtype=np.float64).astype('f')
    inv = 1/np.maximum(x.std(axis=(0,1),dtype=np.float64).astype('f'),.05)

    def gpu(a):
        return torch.as_tensor(a,device=device,dtype=torch.float32)

    def normalize(a):
        return gpu(np.clip((a-mean)*inv,-5.,5.))

    tx = normalize(x)
    ty = gpu((rows[:,6]-rows[:,5])/120.)
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(43,80)
            self.b = nn.Linear(160,64)
            self.c = nn.Linear(64,32)
            self.d = nn.Linear(32,1,bias=False)

        def forward(self,z):
            h = F.silu(self.a(z))
            pair = F.silu(self.b(torch.cat((h,h.flip(1)),dim=2)))
            y = self.d(F.silu(self.c(pair)))
            return y[:,0,0]-y[:,1,0]

    net = Net().to(device)
    assert all(p.is_mps for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.025,foreach=False)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00010)

    def assess(dataset):
        arr, obs, paired = dataset
        net.eval()
        with torch.inference_mode():
            corr = torch.cat([net(z) for z in normalize(obs).split(2048)]).cpu().numpy()*120.
        mask = arr[:,2]!=0
        def scores(error):
            delta = error[mask]-error[paired[mask]]
            return dict(mae=float(abs(error).mean()),paired=float(abs(delta).mean()))
        err = arr[:,5]-arr[:,6]
        old = scores(err)
        new = scores(err+corr)
        return dict(liquid=old,corrected=new,loss=sum(new.values())),corr

    valid = load('validation')
    log = []
    best = None
    steps = 0
    for ep in range(1,EPOCHS+1):
        net.train()
        order = rng.permutation(len(rows))
        for j in range(0,len(order),BATCH):
            ix = order[j:j+BATCH]
            idx = torch.as_tensor(np.r_[ix,match[ix]],device=device,dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            diff = net(tx.index_select(0,idx))-ty.index_select(0,idx)
            a,b = diff.chunk(2)
            loss = F.smooth_l1_loss(a,torch.zeros_like(a),beta=.7)+1.5*F.smooth_l1_loss(a,b,beta=.45)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=False)
            opt.step()
            steps += 1
        decay.step()
        scores,correct = assess(valid)
        log.append(dict(epoch=ep,**scores))
        if best is None or scores['loss']<best[0]:
            best = scores['loss'],ep,{k:v.cpu().clone() for k,v in net.state_dict().items()},correct
    net.load_state_dict(best[2])
    grid = [dict(gain=g,**diagnostic(valid[0],valid[0][:,5]+best[3],roots,g)) for g in GAINS]
    chosen = max(grid,key=lambda x:x['mean'])
    params = dict(mean=mean,inv=inv)
    for k,v in best[2].items():
        params[k[0]+k[2]] = v.numpy().T.copy()
    file = folder/'closeout.npz'
    np.savez_compressed(file,**params)
    test = load('test')
    metrics,corr = assess(test)
    arr,obs,_ = test
    cpu = _x9_forward(obs,params)
    np.testing.assert_allclose(cpu,corr,atol=.01,rtol=.0001)
    np.testing.assert_allclose(_x9_forward(obs[:,::-1],params),-cpu,atol=.002)
    policy = diagnostic(arr,arr[:,5]+cpu,roots,chosen['gain'])
    control = diagnostic(arr,arr[:,5],roots,chosen['gain'])
    result = dict(epochs=log,chosen_epoch=best[1],steps=steps,params=sum(v.numel() for v in net.parameters()),
                  validation=grid,gain=chosen['gain'],test=metrics,test_decisions=policy,liquid_only=control,
                  device=str(next(net.parameters()).device),fallback=False,elapsed=time.monotonic()-start,
                  max_gpu_cpu_error=float(abs(cpu-corr).max()),plan=sha(folder/'fit-plan.json'),weights=sha(file))
    save(folder/'fit.json',result)
    print('MPS fit complete',steps,'updates.')


if __name__=='__main__':
    train(Path(sys.argv[1]))

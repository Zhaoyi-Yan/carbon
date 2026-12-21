"""Only recorded public views reach the frozen encoders. All return labels are computed separately."""
from source6 import *
import numpy as np
import os
import time

def worker_init(base):
    global M
    M = module(base)


def frames(job):
    index, source, row, out = job
    f = source/row['file']
    assert sha(f) == row['sha256']
    doc = json.loads(gzip.decompress(f.read_bytes()))
    seq, cfg = doc['steps'], doc['configuration']
    # Every noninitial, nonterminal state seen from both players. Reconstruct
    # the history tracker without the future board or hidden full_carbon.
    cash = np.array([frame[0]['observation']['players'][0][0]-frame[0]['observation']['players'][1][0]
                     for frame in seq], np.float64)
    assert len(cash) == 300
    t = np.arange(1, 299)
    a = np.stack([cash[t], cash[np.minimum(t+60,299)]-cash[t], cash[np.minimum(t+120,299)]-cash[t],
                  cash[299]-cash[t], np.full_like(cash[t], cash[299])], axis=1)
    labels = np.stack([a, -a], axis=0).astype('f4')
    x = np.empty((2,298,52,15,15), np.float16)
    for side in (0,1):
        tracker, prev = M.ExactMapTracker(side, cfg), None
        for step, pair in enumerate(seq[:299]):
            shared = pair[0]['observation']
            obs = dict(player=side, step=step, players=shared['players'], trees=shared.get('trees', {}),
                       carbon=pair[side]['observation']['carbon'])
            carbon = tracker.update(obs)
            if step:
                st = M.SimState.from_obs(obs, carbon_override=carbon.tolist(), prev_obs=prev)
                # X4-E treats its inferred terrain as known inside simulated leaves.
                x[side,step-1] = M.encode_state_v10(st,side,known_mask=M._ONES_KNOWN,cfg=cfg)
            prev = obs
    assert np.isfinite(x).all()
    np.save(out/f'{index:04}.npy', x.reshape(-1,52,15,15))
    return labels.reshape(-1,5)


def frozen_trunk(net, m):
    # Execute the same convolution and attention blocks, stopping before heads.
    import torch
    from torch.nn import functional as F
    import inspect, textwrap
    assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '0' and torch.backends.mps.is_available()
    src = textwrap.dedent(inspect.getsource(m.TorchNetV10.forward))
    stop = src.index('        if need_policy:')
    src = src[:stop]+'        return h\n'
    src = src.replace('torch.from_numpy(x_np).to(memory_format=', 'torch.from_numpy(x_np).to(device="mps", memory_format=')
    scope = dict(vars(m))
    exec(src,scope)
    import copy
    gpu = copy.copy(net)
    gpu._tw = {k:v.to('mps') for k,v in net._tw.items()}
    gpu._torus_dist_idx = net._torus_dist_idx.to('mps')
    return lambda x:scope['forward'](gpu,x)


def compare(net, trunk, x):
    import torch
    import torch.nn.functional as F
    ref = net.forward(x, need_policy=False, need_value=True)
    h = trunk(x)
    assert h.device.type == 'mps'
    h = h.cpu()
    w = net._tw
    vh = F.silu(F.conv2d(h,w['v_conv.weight'],w['v_conv.bias']))
    v = torch.cat([vh.mean((2,3)),vh.amax((2,3))], dim=1)
    def lin(a,k):
        return F.linear(a,w[k+'.weight'],w[k+'.bias'])
    y = torch.cat([lin(F.silu(lin(v,head+'1')),head+'2') for head in ('v_fc','cd_fc')],1).numpy()
    old = np.stack(ref[4:7],axis=1)
    err = float(abs(y-old).max())
    assert err < .02, err
    return err


def encode(out, base, source):
    import torch
    data = out/'cache'
    data.mkdir(exist_ok=True)
    rows = read(out/'manifest.json')
    marker = data/'views.json'
    inputs = dict(base=sha(base), data=sha(out/'manifest.json'), encoder=sha(Path(__file__)))
    assert inputs['base'] == BASE
    if not marker.exists():
        jobs = [(i,source,r,data) for i,r in enumerate(rows)]
        with ProcessPoolExecutor(4, initializer=worker_init, initargs=(base,)) as pool:
            labels = np.concatenate(list(pool.map(frames,jobs)))
        np.save(data/'labels.npy', labels)
        save(marker, inputs)
    assert read(marker) == inputs
    m = module(base)
    for name, net in zip(NETS, (m._NET_ROLL, m._NET_MAIN)):
        done = data/(name+'.json')
        if done.exists():
            assert read(done)['inputs'] == inputs
            continue
        start = time.monotonic()
        trunk = frozen_trunk(net,m)
        x0 = np.load(data/'0000.npy')[::60].astype('f4')
        err = compare(net, trunk, x0)
        total = len(rows)*596
        buf = np.lib.format.open_memmap(data/(name+'.npy'), 'w+', dtype=np.float16,
                                        shape=(total,225,net.width))
        for i in range(len(rows)):
            x = np.load(data/f'{i:04}.npy')
            for j in range(0,len(x),128):
                h = trunk(x[j:j+128])
                block = h.permute(0,2,3,1).reshape(-1,225,net.width).half().cpu().numpy()
                assert np.isfinite(block).all()
                offset = i*596+j
                buf[offset:offset+len(block)] = block
        buf.flush()
        del buf
        torch.mps.synchronize()
        save(done, dict(inputs=inputs, device='mps', width=net.width, examples=total,
                        trunk_error=err, elapsed=round(time.monotonic()-start,3)))
        torch.mps.empty_cache()
    save(out/'encoding.json', {n:read(data/(n+'.json')) for n in NETS})


if __name__ == '__main__':
    encode(*map(Path,sys.argv[1:4]))

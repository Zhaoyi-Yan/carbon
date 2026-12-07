"""Fixed-budget contrasts for teacher mixing and replay count; no duel data enter fit."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from policy import NPLANES
from network import Policy

ARMS = ('full_style', 'half_style', 'no_style', 'athena_only')
SEEDS = (617, 2411)
EPOCHS = 8
BATCH = 64
PER_EPOCH = 12800
ROLE_WEIGHTS = (1., .85, .65)


def symmetries():
    result = []
    grid = np.arange(225).reshape(15, 15)
    near = [112, 97, 113, 127, 111]
    for mirror in (False, True):
        for turn in range(4):
            cells = np.rot90(np.fliplr(grid) if mirror else grid, turn).ravel().copy()
            moves = np.array([near.index(int(np.flatnonzero(cells == p)[0])) for p in near])
            channels = np.arange(NPLANES)
            for start in (18, 36):
                channels[start + moves] = start + np.arange(5)
            result.append((cells, channels, torch.tensor([*moves, -1])))
    return result


def load_data(rows, cache):
    tensors = {}
    for fold in ('train', 'valid', 'test'):
        chosen = [r for r in rows if r['fold'] == fold and (fold != 'valid' or r['style'] == 0)]
        xs = []
        ys = []
        styles = []
        layouts = []
        for r in chosen:
            with np.load(cache / 'frames' / (r['stem'] + '.npz'), allow_pickle=False) as z:
                xs.append(z['X'])
                ys.append(z['Y'])
            styles += [r['style']] * len(xs[-1])
            layouts += [r['layout']] * len(xs[-1])
        tensors[fold] = {'x': torch.from_numpy(np.concatenate(xs)), 'y': torch.from_numpy(np.concatenate(ys)),
                         'style': np.array(styles), 'layouts': np.array(layouts), 'rows': chosen}
    return tensors


@torch.inference_mode()
def evaluate(model, data, device, ignore_style, only_athena=False):
    output = []
    for i, row in enumerate(data['rows']):
        st = row['style']
        if only_athena and st != 0:
            continue
        nums = np.zeros((3, 3))
        for ids in np.array_split(np.arange(i * 299, (i + 1) * 299), 4):
            x = data['x'][ids].to(device, dtype=torch.float32) * .01
            y = data['y'][ids].to(device, dtype=torch.long)
            mark = torch.full((len(ids),), 0 if ignore_style else st, device=device)
            logits = model(x, mark)
            for j, (start, end) in enumerate(((0, 5), (5, 10), (10, 13))):
                z = logits[:, start:end]
                label = y[:, j]
                mask = label >= 0
                vec = torch.stack([mask.sum(), ((z.argmax(1) == label) & mask).sum(
                ), F.cross_entropy(z, label, ignore_index=-1, reduction='sum')])
                nums[j] += vec.cpu().numpy()
        output.append({'layout': row['layout'], 'style': st, 'metrics': nums.tolist()})
    return output


def summarize(rows):
    a = np.sum([r['metrics'] for r in rows], axis=0)
    return {'accuracy': (a[:, 1] / a[:, 0]).tolist(), 'nll': (a[:, 2] / a[:, 0]).tolist(),
            'weighted_nll': float(np.average(a[:, 2] / a[:, 0], weights=ROLE_WEIGHTS))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    a = parser.parse_args()
    torch.set_num_threads(2)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    rows = json.loads((HERE.parent / 'splits.json').read_text())
    data = load_data(rows, a.cache)
    d = data['train']
    # Keep entire layouts intact; this order is independent of observations and labels.
    layouts = sorted(set(d['layouts']), key=lambda s: hashlib.sha256(
        ('half-layouts/' + s).encode()).hexdigest())
    half = set(layouts[:len(layouts) // 2])
    halfmask = np.isin(d['layouts'], list(half))
    maps = symmetries()
    results = []
    for seed in SEEDS:
        for arm in ARMS:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = Policy(NPLANES).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=.0018, weight_decay=.0008)
            use = halfmask if arm == 'half_style' else np.ones(len(d['style']), bool)
            styles = [0] if arm == 'athena_only' else list(range(5))
            pools = [np.flatnonzero(use & (d['style'] == s)) for s in styles]
            single = arm in ('athena_only', 'no_style')
            initial = evaluate(
                net.eval(),
                data['valid'],
                device,
                single,
                True) if arm == 'full_style' else None
            best = float('inf')
            best_epoch = None
            best_state = None
            hist = []
            for epoch in range(EPOCHS):
                if epoch in (4, 6):
                    for group in opt.param_groups:
                        group['lr'] *= .45
                each = PER_EPOCH // len(pools)
                ids = np.concatenate(
                    [rng.choice(pool, each, replace=len(pool) < each) for pool in pools])
                rng.shuffle(ids)
                net.train()
                for start in range(0, len(ids), BATCH):
                    ix = ids[start:start + BATCH]
                    sp, ch, actions = maps[rng.integers(8)]
                    x = d['x'][ix]
                    x = x.flatten(2)[:, ch][:, :, sp].reshape(x.shape)
                    y = d['y'][ix][:, :, sp].long()
                    y[:, :2] = actions[y[:, :2]]
                    x = x.to(device, dtype=torch.float32) * .01
                    y = y.to(device)
                    st = torch.zeros(
                        len(ix),
                        dtype=torch.long,
                        device=device) if single else torch.as_tensor(
                        d['style'][ix],
                        device=device)
                    out = net(x, st)
                    loss = 0.
                    for j, (b, e) in enumerate(((0, 5), (5, 10), (10, 13))):
                        label = y[:, j]
                        norm = (label >= 0).sum().clamp(min=1)
                        loss += ROLE_WEIGHTS[j] * F.cross_entropy(
                            out[:, b:e], label, ignore_index=-1, reduction='sum') / norm
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.5)
                    opt.step()
                val = summarize(
                    evaluate(
                        net.eval(),
                        data['valid'],
                        device,
                        single,
                        True))['weighted_nll']
                hist.append(val)
                if val < best:
                    best = val
                    best_epoch = epoch + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            net.load_state_dict(best_state)
            test = evaluate(net.eval(), data['test'], device, single, arm == 'athena_only')
            results.append({'arm': arm, 'seed': seed, 'training_layouts': len(set().union(*(set(d['layouts'][pool]) for pool in pools))),
                            'training_seats_by_style': {str(s): len(pool) // 299 for s, pool in zip(styles, pools)},
                            'best_epoch': best_epoch, 'val_history': hist, 'random_initial_athena_validation': summarize(initial) if initial else None,
                            'athena_test': summarize([r for r in test if r['style'] == 0]), 'test_rows': test})
    (HERE / 'ablation.json').write_text(json.dumps({'seeds': SEEDS, 'epochs': EPOCHS, 'batch_size': BATCH, 'frames_per_epoch': PER_EPOCH,
                                                    'half_layouts': sorted(half), 'validation_criterion': 'Athena validation weighted NLL for every arm; test examined only after selection',
                                                   'role_order': ['collector', 'planter', 'base'], 'device': device, 'runs': results}, indent=1) + '\n')
    for r in results:
        print(r['arm'], r['seed'], r['athena_test'])


if __name__ == '__main__':
    main()

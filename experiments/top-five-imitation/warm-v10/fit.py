"""Fine-tune the deployed general-style CNN on public teacher moves."""
import argparse
import base64
import copy
import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from prepare import BASE, DIGEST, HERE, ROOT
sys.path.insert(0, str(ROOT / "experiments/v7"))
from master_full import arrays, encoded, original
sys.path.insert(0, str(ROOT / "experiments/v6r"))
from train import symmetries
from benchmark import configure_engine, load_strategy

STYLE = 20
SEED = 812063
EPOCHS = 3
BATCH = 32


def collect(rows, work):
    fields = {k: [] for k in ("x", "s", "a", "teacher", "game")}
    for i, row in enumerate(rows):
        with np.load(work / (row["stem"] + ".npz"), allow_pickle=False) as z:
            for k in ("x", "s", "a"):
                fields[k].append(z[k])
            length = len(z["x"])
        fields["teacher"].append(np.full(length, row["style"]))
        fields["game"].append(np.full(length, i))
    return {k: torch.from_numpy(np.concatenate(chunks)) for k, chunks in fields.items()}


def board_batch(data, ix, device, augmentation=None):
    x, a, s = [data[key][ix] for key in ("x", "a", "s")]
    if augmentation is not None:
        cells, planes, moves = augmentation
        x = x.flatten(2)[:, planes][:, :, cells].reshape(x.shape)
        a = a[:, :, cells].long()
        a[:, 0] = moves[a[:, 0]]
    return x.to(device).float() * .01, a.to(device).long(), s.to(device)


def native_check(path, model, data):
    configure_engine()
    strategy = load_strategy("parity_" + path.stem, path)
    assert strategy._SEARCH_OK
    x, _, s = board_batch(data, np.array([0, 9, 25, 63]), "cpu")
    ids = torch.full((len(x),), STYLE, dtype=torch.long)
    logits, values = model.cpu()(x, ids, s)
    w, b, v = strategy._net()(x.numpy(), ids.numpy(), s.numpy())
    error = max((logits.detach() - torch.from_numpy(np.concatenate((w, b), axis=-1))).abs().max().item(),
                (values.detach() - torch.from_numpy(v)).abs().max().item())
    if error > .003:
        raise ValueError(f"Native entry and training net differ by {error}")
    return error


@torch.inference_mode()
def evaluate(model, data, device, indices=None):
    sums = np.zeros((5, 2, 3))
    ids = np.arange(len(data["x"])) if indices is None else indices
    for start in range(0, len(ids), BATCH):
        ix = ids[start:start+BATCH]
        x, a, s = board_batch(data, ix, device)
        style = torch.full((len(x),), STYLE, device=device)
        z, _ = model(x, style, s)
        for role, (lo, hi) in enumerate(((0, 5), (5, 8))):
            label = a[:, role]
            logp = z[:, :, lo:hi].log_softmax(-1)
            ce = -logp.gather(-1, label.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            active = label >= 0
            stats = torch.stack((active.sum(1), ((logp.argmax(-1) == label) & active).sum(1),
                                 (ce * active).sum(1)), 1).cpu().numpy()
            np.add.at(sums[:, role], data["teacher"][ix].numpy(), stats)
    total = sums.sum(0)
    score = np.mean(np.average(sums[sums[:, 0, 0] > 0, :, 2] / sums[sums[:, 0, 0] > 0, :, 0],
                               axis=1, weights=(1., .45)))
    return dict(selection_loss=float(score), counts=total[:, 0].astype(int).tolist(),
                accuracy=(total[:, 1] / total[:, 0]).tolist(), by_teacher=sums.tolist())


def train_epoch(model, guide, data, opt, rng, maps, device):
    # Each teacher contributes the same number of draws, including all three RyanX versions.
    teachers = data["teacher"].numpy()
    order = np.concatenate([rng.choice(np.flatnonzero(teachers == t), 832) for t in range(5)])
    rng.shuffle(order)
    for start in range(0, len(order), BATCH):
        ix = order[start:start+BATCH]
        x, a, s = board_batch(data, ix, device, maps[rng.integers(len(maps))])
        style = torch.full((len(x),), STYLE, device=device)
        with torch.no_grad():
            guide_logits, old_value = guide(x, style, s)
        z, value = model(x, style, s)
        loss = F.smooth_l1_loss(value, old_value, beta=.15)
        for role, (lo, hi, weight) in enumerate(((0, 5, 1.), (5, 8, .45))):
            y = a[:, role]
            mask = y >= 0
            logp = z[:, :, lo:hi].log_softmax(-1)
            old = guide_logits[:, :, lo:hi].log_softmax(-1)
            ce = -logp.gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            kl = (old.exp() * (old - logp)).sum(-1)
            per_team = ((ce + .8 * kl) * mask).sum(1) / mask.sum(1).clamp_min(1)
            loss += weight * per_team.sum() / mask.any(1).sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()


def export(base, net, work):
    net.export(work / "main.npz")
    old = arrays(encoded(base))
    with np.load(work / "main.npz", allow_pickle=False) as weights:
        for k, value in old.items():
            if k not in ("snames", "meta"):
                old[k] = weights[k].astype(value.dtype)
    buf = io.BytesIO()
    np.savez_compressed(buf, **old)
    replacement = base64.b64encode(buf.getvalue()).decode()
    text, n = re.subn(r'^_WEIGHTS = "[^"\n]+"$', '_WEIGHTS = "' + replacement + '"',
                      base.read_text(), flags=re.M)
    assert n == 1 and len(text.encode()) <= 10_000_000
    target = HERE / "submission.py"
    compile(text, str(target), "exec")
    target.write_text(text)
    return target


def main(work):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    base = work / "v10.py"
    assert hashlib.sha256(base.read_bytes()).hexdigest() == DIGEST
    rows = json.loads((HERE.parent / "splits.json").read_text())
    data = {fold: collect([r for r in rows if r["fold"] == fold], work) for fold in ("train", "valid", "test")}
    guide = original(base).eval()
    with torch.inference_mode():
        parity = native_check(base, guide, data["valid"])
    model = copy.deepcopy(guide).to(device)
    guide.to(device).requires_grad_(False)
    # Keep archived style identities and value heads intact. Value distillation constrains trunk drift.
    for module in (model.style, model.pool, model.v2, model.v3):
        module.requires_grad_(False)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=.000025, weight_decay=0)
    maps = symmetries()
    history = [evaluate(guide, data["valid"], device)]
    best_loss = history[0]["selection_loss"]
    best = None
    selected = 0
    for epoch in range(1, EPOCHS + 1):
        train_epoch(model.train(), guide, data["train"], opt, rng, maps, device)
        result = evaluate(model.eval(), data["valid"], device)
        history.append(result)
        if result["selection_loss"] < best_loss:
            selected, best_loss = epoch, result["selection_loss"]
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best is None:
        # Keep the best trained checkpoint separately even if it fails to improve validation.
        raise RuntimeError("No epoch improved on unchanged v10; no candidate selected")
    model.load_state_dict(best)
    target = export(base, model, work)
    fitted = original(target).eval().to(device)
    test = data["test"]
    prior_games = json.loads(subprocess.check_output(["git", "-C", str(ROOT), "show",
                BASE.split(":")[0] + ":experiments/carbon-top5-dec07/replay-index.json"]))
    prior = {(r["id"], r["game"]) for r in prior_games}
    new_games = [i for i, r in enumerate(r for r in rows if r["fold"] == "test") if (r["id"], r["game"]) not in prior]
    new = np.flatnonzero(np.isin(test["game"].numpy(), new_games))
    report = {"baseline_sha256": DIGEST, "candidate_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
              "training_seed": SEED, "selected_epoch": selected, "validation": history,
              "baseline_test": evaluate(guide, test, device), "candidate_test": evaluate(fitted, test, device),
              "baseline_test_outside_v10_field_index": evaluate(guide, test, device, new),
              "candidate_test_outside_v10_field_index": evaluate(fitted, test, device, new),
              "baseline_native_error": parity, "device": device, "samples_per_epoch": 4160}
    with torch.inference_mode():
        report["candidate_export_error"] = native_check(target, model, test)
    (HERE / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    main(ap.parse_args().work)

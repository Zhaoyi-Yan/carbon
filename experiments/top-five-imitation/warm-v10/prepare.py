"""Re-encode top-five demonstrations with the deployed v10 observation pipeline."""
import argparse
import gzip
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = "carbon-baseline-yan-qq-v10:experiments/carbon-top5-dec07/yan-v10-field.py"
DIGEST = "11bd5b59d440bc41a201a55ca1b803328665440fd1ff3215d36f505ab78560b5"
sys.path.insert(0, str(ROOT))
from benchmark import configure_engine, load_strategy


def init_encoder(path):
    global policy
    configure_engine()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST
    policy = load_strategy("frozen_v10_encoder", path)


def extract(task):
    row, game, cache, out = task
    raw = (cache / game["file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == game["sha256"]
    replay = json.loads(gzip.decompress(raw))
    frames, cfg, side = replay["steps"], replay["configuration"], row["seat"]
    assert len(frames) == 300 and all(p["status"] == "DONE" for p in frames[-1])
    # One uniformly selected move per time bin and the opening, with a stable per-seat seed.
    rng = np.random.default_rng(int(row["layout"][:12], 16) + side)
    steps = {0, *(int(rng.choice(group)) for group in np.array_split(np.arange(1, 299), 63))}
    tracker = policy.BeliefTracker(policy._Bel, side)
    previous = None
    boards, actions, scalars = [], [], []
    for t, (before, after) in enumerate(zip(frames, frames[1:])):
        board = before[0]["observation"]
        players = board["players"]
        observation = dict(players=players, trees=board["trees"], step=t, player=side,
                           carbon=before[side]["observation"]["carbon"])
        act = after[side]["action"] or {}
        carbon, known = tracker.step(players, t, observation["carbon"])
        carbon, known = policy._sense_tree_carbon(tracker.bel, observation, cfg, previous, carbon, known)
        if t in steps:
            x = policy.encode(players, t, side, carbon, known, previous)
            labels = np.stack(policy.labels(players, side, act))
            own = players[side]
            if own[0] < min(cfg["recCollectorCost"], cfg["recPlanterCost"]) or len(own[2]) >= cfg["workerLimit"]:
                labels[1].fill(-1)
            boards.append(np.clip(np.rint(x * 100), 0, 255).astype(np.uint8))
            actions.append(labels)
            scalars.append(policy._scalars(players, t, side))
        tracker.set_actions(players, act)
        previous = players
    np.savez_compressed(out / (row["stem"] + ".npz"), x=boards, a=actions, s=np.float32(scalars))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("work", type=Path)
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    baseline = args.work / "v10.py"
    baseline.write_bytes(subprocess.check_output(["git", "-C", str(ROOT), "show", BASE]))
    assert hashlib.sha256(baseline.read_bytes()).hexdigest() == DIGEST
    sources = json.loads((HERE.parent / "sources.json").read_text())
    teachers = [entry["id"] for entry in sources["teachers"]]
    games = {(g["id"], g["game"]): g for g in sources["games"]}
    rows = json.loads((HERE.parent / "splits.json").read_text())
    tasks = []
    for row in rows:
        game = games[row["id"], row["game"]]
        assert game["seats"][row["seat"]]["id"] == teachers[row["style"]]
        assert all(not s["name"].lower().startswith("yan-") for s in game["seats"])
        tasks.append((row, game, args.cache, args.work))
    with ProcessPoolExecutor(4, initializer=init_encoder, initargs=(baseline,)) as pool:
        for _ in pool.map(extract, tasks, chunksize=4):
            pass


if __name__ == "__main__":
    main()

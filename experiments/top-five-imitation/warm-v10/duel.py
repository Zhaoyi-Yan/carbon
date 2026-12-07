"""Run paired screening and conditional independent confirmation under the frozen protocol."""
import argparse
import collections
import gzip
import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from prepare import DIGEST, HERE, ROOT
from benchmark import configure_engine, new_game

def read(path):
    return json.loads(path.read_text())


def load_layout_id():
    # Resolve the separate replay encoder without shadowing this directory's prepare.py.
    sys.path.append(str(HERE.parent))
    spec = importlib.util.spec_from_file_location("expert_layout", HERE.parent / "prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.layout_id


def verify(record):
    from zerosum_env.envs.carbon import carbon
    state, env = new_game(record["seed"], 300)
    turns = record["actions_and_post_cash"]
    assert len(turns) == record["turns"]
    for actions, cash in turns:
        for entry, act in zip(state, actions):
            entry.action = act
        carbon.compute_next_board(state, env)
        assert all(abs(state[0].observation.players[s][0] - cash[s]) < .005 for s in (0, 1))
    assert all(abs(state[s].reward - record["scores"][s]) < .005 for s in (0, 1))


def phase(name, seeds, work, candidate, base, digest, layouts, env):
    pending = set((s, k) for s in seeds for k in (0, 1))
    accepted, attempts = [], []
    for attempt, jobs in enumerate((3, 2, 1)):
        batch_seeds = [s for s in seeds if any((s, k) in pending for k in (0, 1))]
        if not batch_seeds:
            break
        path = work / f"{name}-{attempt}.jsonl"
        args = [sys.executable, str(ROOT / "scripts/selfplay.py"), "--candidate", str(candidate),
                "--baseline", str(base), "--jobs", str(jobs), "--seeds", *map(str, batch_seeds),
                "--record-actions", "--output", str(path)]
        with path.with_suffix(".log").open("w") as log:
            status = subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if status.returncode not in (0, 2):
            raise RuntimeError(path.with_suffix(".log").read_text()[-1500:])
        raw = path.read_bytes()
        archived = HERE / (path.name + ".gz")
        archived.write_bytes(gzip.compress(raw, mtime=0))
        records = [json.loads(line) for line in raw.splitlines()]
        assert len(records) == 2 * len(batch_seeds)
        for r in records:
            sides = [p["sha256"] for p in r["players"]]
            assert set(sides) == {DIGEST, digest}
            seat = sides.index(digest)
            key = r["seed"], seat
            eligible = key in pending and r["status"] == "completed"
            result = dict(seed=key[0], canonical_layout=layouts[key[0]], candidate_seat=seat,
                          status=r["status"], turns=r["turns"], batch=attempt, accepted=eligible,
                          faults=[p["failure"] for p in r["players"]])
            if eligible:
                verify(r)
                result.update(win=r["winner"] == seat, draw=r["winner"] is None,
                              scores=[r["scores"][seat], r["scores"][1-seat]],
                              margin=round(r["cash"][seat] - r["cash"][1-seat], 2))
                accepted.append(result)
                pending.remove(key)
            attempts.append(result)
    margin_by_map = collections.defaultdict(float)
    for r in accepted:
        margin_by_map[r["seed"]] += r["margin"]
    seat_margins = [round(sum(r["margin"] for r in accepted if r["candidate_seat"] == k), 2) for k in (0, 1)]
    wins = sum(r["win"] for r in accepted)
    positive_maps = sum(v > 0 for v in margin_by_map.values())
    passed = (not pending and wins > len(accepted)/2 and sum(seat_margins) > 0
              and positive_maps > len(seeds)/2 and (name == "screen" or min(seat_margins) > 0))
    return dict(games=attempts, completed=len(accepted), wins=wins, draws=sum(r["draw"] for r in accepted),
                seat_margins=seat_margins, positive_maps=positive_maps, passed=passed,
                early=sum(r["turns"] < 299 for r in accepted),
                mean_margin=round(statistics.mean(r["margin"] for r in accepted), 2) if accepted else None)


def main(work):
    configure_engine()
    protocol = read(HERE / "protocol.json")
    candidate, base = HERE / "submission.py", work / "v10.py"
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    assert digest == read(HERE / "training.json")["candidate_sha256"]
    assert hashlib.sha256(base.read_bytes()).hexdigest() == DIGEST
    seen = {r["layout"] for r in read(HERE.parent / "splits.json")}
    seen.update(read(HERE.parent / "vs-v10/protocol.json")["canonical_layouts"])
    canonical = load_layout_id()
    layouts = {}
    for seed in protocol["screen"] + protocol["confirmation"]:
        state, _ = new_game(seed, 300)
        layout = canonical(state[0].observation)
        assert layout not in seen
        seen.add(layout)
        layouts[seed] = layout
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("CARBON_DEBUG", None)
    report = dict(candidate_sha256=digest, baseline_sha256=DIGEST)
    for name in ("screen", "confirmation"):
        report[name] = phase(name, protocol[name], work, candidate, base, digest, layouts, env)
        (HERE / "duels.json").write_text(json.dumps(report, indent=2) + "\n")
        if not report[name]["passed"]:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    main(p.parse_args().work)

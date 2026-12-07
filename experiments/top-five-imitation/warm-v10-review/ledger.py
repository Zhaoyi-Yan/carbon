"""Attribute every cent of the eight warm-start duels to referee cash events."""
import collections
import gzip
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/v6r")]
from benchmark import configure_engine, new_game
from close_replay import referee_events
configure_engine()
from zerosum_env.envs.carbon import carbon

GROUPS = {"transport": ("bank", "base_collision"), "trees": ("tree_yield", "tree_collision"),
          "plant_or_seize": ("plant", "seize"), "recruit": ("hire_collector", "hire_planter"),
          "rounding": ("rounding",)}


def analyze(record, candidate):
    seat = [p["sha256"] for p in record["players"]].index(candidate)
    state, env = new_game(record["seed"], 300)
    cumulative = [collections.Counter(), collections.Counter()]
    checkpoints = {}
    events = []
    with referee_events(events):
        for t, (actions, cash) in enumerate(record["actions_and_post_cash"], 1):
            events.clear()
            for s, a in zip(state, actions):
                s.action = a
            carbon.compute_next_board(state, env)
            players = state[0].observation.players
            assert all(abs(p[0] - c) < .005 for p, c in zip(players, cash))
            for name, who, amount, *detail in events:
                if name in {e for keys in GROUPS.values() for e in keys}:
                    cumulative[who][name] += amount
            if t in (25, 50, 75, 100, 150, 200, 250, 275, 290, 299):
                result = {group: sum(cumulative[seat][event] - cumulative[1-seat][event] for event in keys)
                          for group, keys in GROUPS.items()}
                assert abs(sum(result.values()) - (cash[seat] - cash[1-seat])) < .02
                result["cash"] = cash[seat] - cash[1-seat]
                for k, f in (("cargo", lambda p: sum(w[1] for w in p[2].values())),
                             ("tree_count", lambda p: len(p[3])), ("workers", lambda p: len(p[2]))):
                    result[k] = f(players[seat]) - f(players[1-seat])
                checkpoints[t] = {k: round(v, 2) for k, v in result.items()}
    return dict(seed=record["seed"], candidate_seat=seat, checkpoints=checkpoints)


def main():
    previous = HERE.parent / "warm-v10"
    sha = json.loads((previous / "training.json").read_text())["candidate_sha256"]
    with gzip.open(previous / "screen-0.jsonl.gz") as f:
        rows = [analyze(json.loads(line), sha) for line in f]
    summary = {}
    for t in rows[0]["checkpoints"]:
        all_rows = [r["checkpoints"][t] for r in rows]
        summary[t] = {k: round(statistics.mean(r[k] for r in all_rows), 2) for k in all_rows[0]}
        summary[t]["ahead"] = sum(r["cash"] > 0 for r in all_rows)
    (HERE / "ledger.json").write_text(json.dumps(dict(mean=summary, games=rows), indent=2) + "\n")
    for t, row in summary.items():
        print(t, row)
    for r in rows:
        print(r["seed"], r["candidate_seat"], r["checkpoints"][299])


if __name__ == "__main__":
    main()

"""Attach realized first-ownership yield and cost to both seats' tree decisions."""
import gzip
import json
import sys
from pathlib import Path

from ledger import HERE, ROOT, carbon, new_game
sys.path.insert(0, str(ROOT / "experiments/v7"))
from tree_investment import ownership


def frame(state, step, actions):
    obs = state[0].observation
    return [dict(observation=dict(step=step, players=obs.players, trees=obs.trees), action=a) for a in actions]


def main():
    warm = HERE.parent / "warm-v10"
    sha = json.loads((warm / "training.json").read_text())["candidate_sha256"]
    rows = []
    with gzip.open(warm / "screen-0.jsonl.gz") as file:
        for line in file:
            game = json.loads(line)
            state, env = new_game(game["seed"], 300)
            frames = [frame(state, 0, [{}, {}])]
            for step, (acts, cash) in enumerate(game["actions_and_post_cash"], 1):
                for s, a in zip(state, acts):
                    s.action = a
                carbon.compute_next_board(state, env)
                frames.append(frame(state, step, acts))
            for side in (0, 1):
                spells = ownership(dict(steps=frames, configuration=env.configuration), side)
                rows.extend(dict(**sp, seed=game["seed"], seat=side,
                                 player="warm" if game["players"][side]["sha256"] == sha else "v10")
                            for sp in spells)
    (HERE / "purchases.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    for lo, hi in ((1, 299), (1, 50), (51, 100), (101, 200), (201, 250), (251, 280), (281, 299)):
        for player in ("v10", "warm"):
            for kind in ("plants", "seizes"):
                s = [r for r in rows if lo <= r["begins"] <= hi and r["player"] == player and r["kind"] == kind]
                print(lo, hi, player, kind, len(s), round(sum(r["cost"] for r in s)/8),
                      round(sum(r["gross_income"] for r in s)/8), sum(r["first_repaid"] is None for r in s))


if __name__ == "__main__":
    main()

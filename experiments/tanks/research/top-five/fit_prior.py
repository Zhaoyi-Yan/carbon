"""Refit the movement prior from public arena replays; inference only needs stdlib."""
import argparse
import importlib.util
import json
import math
import runpy
from pathlib import Path


def movement_class(value):
    if value < -0.3:
        return 0
    return 2 if value > 0.3 else 1


def examples(frames, world_class, features, identities):
    header = next(frames)
    previous = older = world = None
    for frame in frames:
        if frame.get("type") != "frame":
            continue
        if (previous and older and previous["phase"] == "battle" and
                previous["tick"] % 8 == 0 and frame["tick"] - previous["tick"] == 4):
            if world is None:
                world = world_class(header["map"], previous["zone"])
            for me, after in zip(previous["players"], frame["players"]):
                if me["id"] not in identities or not me["alive"] or not after["alive"]:
                    continue
                x, y, angle = me["x"], me["y"], me["angle"]
                visible = []
                for enemy, before in zip(previous["players"], older["players"]):
                    if not enemy["alive"] or enemy["id"] == me["id"]:
                        continue
                    gap = math.hypot(enemy["x"] - x, enemy["y"] - y)
                    if gap <= 420 and world.clear(x, y, enemy["x"], enemy["y"], 5):
                        visible.append((gap, enemy, before))
                if not visible:
                    continue
                _, target, before = min(visible, key=lambda item: item[0])
                vector = features(world, previous, me, target, previous["bullets"],
                                  15 * (target["x"] - before["x"]), 15 * (target["y"] - before["y"]))
                rotation = (after["angle"] - angle + math.pi) % (2 * math.pi) - math.pi
                # The displacement spans four physics steps. The average heading
                # is 5/8 of the way from the first decision angle to the next.
                heading = angle + 0.625 * rotation
                forward = (after["x"] - x) * math.cos(heading) + (after["y"] - y) * math.sin(heading)
                yield (vector, movement_class(15 * forward / me["moveSpeed"]),
                       movement_class(15 * rotation / me["turnSpeed"]))
        older, previous = previous, frame


def fit(args):
    import numpy as np
    from sklearn.ensemble import ExtraTreesRegressor

    manifest = json.loads(args.manifest.read_text())
    spec = importlib.util.spec_from_file_location("arena_replay_reader", args.reader)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    policy = runpy.run_path(str(args.candidate))
    files = {p.stem: p for folder in args.replays for p in folder.glob("*.gz")}
    groups = {"train": [], "valid": []}
    for mid, (split, expected) in manifest["matches"].items():
        rows = list(examples(reader.iter_replay(files[mid]), policy["World"],
                             policy["combat_features"], set(manifest["identities"])))
        if len(rows) != expected:
            raise ValueError(f"{mid}: expected {expected} observations, got {len(rows)}")
        groups[split].extend(rows)

    def arrays(rows):
        features, move, turn = zip(*rows)
        labels = np.column_stack((np.eye(3)[list(move)], np.eye(3)[list(turn)]))
        return np.asarray(features), labels

    train, labels = arrays(groups["train"])
    valid, target = arrays(groups["valid"])
    forest = ExtraTreesRegressor(n_estimators=14, max_depth=9, min_samples_leaf=14,
                                 max_features=0.85, random_state=41, n_jobs=2).fit(train, labels)
    predicted = forest.predict(valid)
    for action, column in (("move", 0), ("turn", 3)):
        columns = slice(column, column + 3)
        accuracy = (predicted[:, columns].argmax(1) == target[:, columns].argmax(1)).mean()
        print(f"{action}: {accuracy:.6f}")

    forest_data = []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        nodes = []
        for i, (left, right) in enumerate(zip(tree.children_left, tree.children_right)):
            if left < 0:
                nodes.append([int(round(100 * value)) for value in tree.value[i, :, 0]])
            else:
                nodes.append([int(tree.feature[i]), round(float(tree.threshold[i]), 5), int(left), int(right)])
        forest_data.append(nodes)
    args.output.write_text(json.dumps(forest_data, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reader", type=Path, required=True, help="Official read_replay.py")
    parser.add_argument("--candidate", type=Path, required=True, help="Reconstructed prior-v3.py")
    parser.add_argument("--replays", type=Path, nargs="+", required=True, help="Directories containing MATCH_ID.gz")
    parser.add_argument("--output", type=Path, required=True)
    fit(parser.parse_args())

"""Public-board collector choice features and one-turn contested-cell adjustments."""
import numpy as np

_CT_ACTIONS = ("NONE", "UP", "RIGHT", "DOWN", "LEFT")
_ct_r, _ct_c = np.divmod(np.arange(225), 15)
_CT_STEP = np.stack([((_ct_r + r) % 15) * 15 + (_ct_c + c) % 15
                     for r, c in ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1))], axis=1)
_ct_dr = abs(_ct_r[:, None] - _ct_r)
_ct_dc = abs(_ct_c[:, None] - _ct_c)
_CT_DIST = np.minimum(_ct_dr, 15 - _ct_dr) + np.minimum(_ct_dc, 15 - _ct_dc)


def _ct_rows(players, side, step, previous):
    own, opp = players[side], players[1 - side]
    units = [(key, pos, cargo) for key, (pos, cargo, role) in own[2].items()
             if role == 'COLLECTOR']
    if not units:
        return [], None
    keys, positions, loads = zip(*units)
    pos = np.array(positions)
    cargo = np.array(loads)[:, None, None]
    land = _CT_STEP[pos]
    dist = _CT_DIST[land]
    columns = []

    def add(value):
        columns.append(np.broadcast_to(value, land.shape))

    def nearest(places):
        return dist[:, :, list(places)].min(2) if len(places) else np.full(land.shape, 15)

    def proximity(d):
        add(np.minimum(d, 7) / 7)
        add(d == 0)
        add(d == 1)

    add(np.arange(5) == 0)
    add(np.log1p(cargo[:, :, 0]) / 6)
    add(step / 299)
    home = nearest(own[1].values())
    proximity(home)
    proximity(nearest(opp[1].values()))
    for p in (own, opp):
        ts = [tree[0] for tree in p[3].values()]
        td = nearest(ts)
        proximity(td)
        add((dist[:, :, ts] == 1).sum(2) / 3 if ts else 0)
    foes = list(opp[2].values())
    if foes:
        ep = [w[0] for w in foes]
        ec = np.array([w[1] for w in foes])
        is_c = np.array([w[2] == 'COLLECTOR' for w in foes])
        de = dist[:, :, ep]
    else:
        ec, is_c = np.array([0]), np.array([False])
        de = np.full((*land.shape, 1), 15)
    for mask in (is_c & (ec <= cargo), is_c & (ec > cargo), is_c & (ec >= 75), ~is_c):
        d = np.where(mask, de, 15).min(2)
        proximity(d)
        add(np.where(mask, de <= 2, False).sum(2).clip(0, 4) / 4)
    add(np.max(np.where((de <= 1) & (ec > cargo), np.log1p(ec) / 6, 0), axis=2))
    allies = list(own[2].values())
    allied = np.array([w[0] for w in allies])
    other = allied != pos[:, None]
    proximity(np.where(other[:, None, :], dist[:, :, allied], 15).min(2))
    prev = previous[side][2] if previous is not None else {}
    prevpos = np.array([prev.get(key, [p])[0] for key, p in zip(keys, pos)])
    add(land == prevpos[:, None])
    add(_CT_DIST[prevpos[:, None], land] == 2)
    add((home < home[:, :1]) * (cargo[:, :, 0] > 60))
    return keys, np.stack(columns, axis=-1).astype(np.float32)


def _ct_tactics(obs, previous, act, worker_logits):
    players, side = obs['players'], obs['player']
    own, opp = players[side], players[1 - side]
    own_collectors = [(k, p, c) for k, (p, c, r) in own[2].items() if r == 'COLLECTOR']
    foes = list(opp[2].values())
    if not foes or not own_collectors:
        return act
    ep = np.array([f[0] for f in foes])
    engaged = [(k, p, c) for k, p, c in own_collectors if _CT_DIST[p, ep].min() <= 2]
    if not engaged:
        return act
    keys, inputs = _ct_rows(players, 1 - side, obs['step'], previous)
    if not keys:
        return act
    logits = (np.maximum(inputs @ _CT_W1 + _CT_B1, 0) @ _CT_W2 + _CT_B2).squeeze(-1)
    logits -= logits.max(1, keepdims=True)
    prob = np.exp(logits)
    prob = 0.90 * prob / prob.sum(1, keepdims=True) + 0.02
    enemy = [opp[2][k] for k in keys]
    enemy_load = np.array([w[1] for w in enemy])
    squares = _CT_STEP[[w[0] for w in enemy]]
    homes = list(own[1].values())
    enemy_homes = list(opp[1].values())
    # The governor runs after the main search. Reserve every final allied landing,
    # including an intended handoff between collectors and a new recruit.
    planned = {k: int(_CT_STEP[v[0], _CT_ACTIONS.index(act.get(k, 'NONE'))])
               for k, v in own[2].items()}
    counts = np.bincount(list(planned.values()) + [p for k, p in own[1].items() if k in act],
                         minlength=225)
    for k, pos, cargo in sorted(engaged, key=lambda unit: -unit[2]):
        old = _CT_ACTIONS.index(act.get(k, 'NONE'))
        original = planned[k]
        if counts[original] > 1 or (original in homes and cargo >= 30):
            continue
        labels = _CT_STEP[pos]
        likelihood = ((labels[:, None, None] == squares[None, :, :]) * prob).sum(2)
        bad = enemy_load <= cargo
        death = 1 - np.prod(1 - likelihood[:, bad], axis=1)
        heavier = ~bad
        loot = likelihood[:, heavier] @ np.minimum(enemy_load[heavier], 400)
        lost = (np.minimum(cargo, 460) * 1.45 + 48) * death
        loot *= (1 - death) * 0.95
        # Before choosing a tactical alternative charge for leaving the search plan,
        # delaying a loaded return, and reversing the network's own action preference.
        dist_home = _CT_DIST[labels][:, homes].min(1)
        root = worker_logits[pos]
        value = loot - lost - np.maximum(0, dist_home - dist_home[old]) * min(cargo * .09, 30)
        value -= np.minimum(np.maximum(0, root[old] - root), 5) * 4.0
        value[(counts[labels] > 0) | np.isin(labels, enemy_homes)] = -1e6
        value[old] = loot[old] - lost[old]
        best = int(np.argmax(value))
        if best == old or value[best] - value[old] < 38:
            continue
        if not (death[old] >= .23 and cargo >= 50 or loot[best] >= 50):
            continue
        counts[original] -= 1
        counts[labels[best]] += 1
        if best:
            act[k] = _CT_ACTIONS[best]
        else:
            act.pop(k, None)
    return act

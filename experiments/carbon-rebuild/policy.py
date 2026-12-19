# Orbit. This section is appended to the pinned upstream runtime by build.py.
_S_STATS = {"searched": 0, "changed": 0, "depth": 0, "alternatives": 0}
_CLOCK = time.perf_counter


def _root_logits(obs, other, mine, theirs):
    # Rotate each seat to both canonical orientations, undo directions before
    # averaging. Positions in the input planes are all board scalars.
    me = obs["player"]
    syms = canonical_syms(obs, me)[:2] + canonical_syms(other, 1 - me)[:2]
    x = np.stack([d4_transform_grid(plane, sym)
                  for plane, sym in zip((mine, mine, theirs, theirs), syms)])
    moves, hires, _ = _NET.forward_batch(x)
    raw = [invert_sym_logits(moves[i], hires[i], s) for i, s in enumerate(syms)]
    return [(raw[i][k] + raw[i + 1][k]) * .5 for i in (0, 2) for k in (0, 1)]


def _destinations(board, side, order):
    for wid, (pos, load, kind) in board.workers[side].items():
        yield move_pos(pos, ACT_TO_IDX[order.get(wid)]), load, kind


def _valid(board, side, order):
    cells = [pos for pos, _, _ in _destinations(board, side, order)]
    cells.extend(pos for bid, pos in board.bases[side].items() if bid in order)
    return len(cells) == len(set(cells))


def _plans(board, side, mv, rc, other_action, cfg, width):
    """K-best disjoint team assignments. A base and a moving worker bid for
    the same space. An extra beam favours empty interceptors on predicted lanes.
    Keep the network score separate so intercepts must earn their way in sim.
    """
    enemy = 1 - side
    workers = board.workers[side]
    bases = set(board.bases[side].values())
    forbidden = set(board.bases[enemy].values())
    left = cfg.get("episodeSteps", 300) - 1 - board.step
    hazard = [_INF] * N
    for pos, load, kind in board.workers[enemy].values():
        if kind == "COLLECTOR":
            for q in (pos,) + NB4[pos]:
                hazard[q] = min(hazard[q], load)
    targets = {q: (load, kind) for q, load, kind in _destinations(board, enemy, other_action)}
    items = []
    for wid, (pos, load, kind) in sorted(workers.items(), key=lambda kv: -kv[1][1]):
        col = kind == "COLLECTOR"
        distance = min(RING_DIST[pos][b] for b in bases)
        actions = []
        for a, name in enumerate(ACTIONS):
            q = move_pos(pos, a)
            if q in forbidden:
                continue
            score = float(mv[a, pos])
            if col and load >= 10 and distance <= left <= distance + 2:
                d = min(RING_DIST[q][b] for b in bases)
                score -= 18 * (d > left - 1) + 3 * (d >= distance)
            if col and load > 0 and hazard[q] <= load:
                # A deposit is resolved AFTER collisions, even on our own base.
                score -= min(15., load / 17 + 2) * (.25 if left == distance else 1.)
            if not col and hazard[q] < _INF:
                score -= 4.5
            attack = 0.
            if col and q in targets:
                cargo, unit = targets[q]
                if unit == "PLANTER" or cargo > load:
                    attack = 3. + min(5., cargo / 35)
            actions.append((name, 1 << q, score, attack, 0))
        items.append((wid, actions))
    if left > 15 and len(workers) < cfg.get("workerLimit", 10):
        for bid, pos in board.bases[side].items():
            choices = [(None, 0, float(rc[0, pos]), 0., 0)]
            for a in (1, 2):
                price = cfg.get("recCollectorCost" if a == 1 else "recPlanterCost", 30.)
                choices.append((REC_ACTIONS[a], 1 << pos, float(rc[a, pos]), 0., price))
            items.append((bid, choices))
    plans = {}
    for pressure in (0, 1):
        beam = [(0., 0., 0, (), board.cash[side], len(workers))]
        for uid, choices in items:
            nxt = []
            for rank, prior, cells, order, cash, count in beam:
                for name, bit, lp, attack, price in choices:
                    if cells & bit or price > cash or (price and count >= cfg.get("workerLimit", 10)):
                        continue
                    nxt.append((rank + lp + pressure * attack, prior + lp, cells | bit,
                                order + ((uid, name),) if name else order,
                                cash - price, count + int(price > 0)))
            nxt.sort(key=lambda row: -row[0])
            beam = nxt[:width]
        for _, p, _, order, _, _ in beam[:width if not pressure else 4]:
            plans[order] = p
    return [(dict(key), score) for key, score in plans.items()]


def _replies(plans, greedy, state, side):
    # Use a common set for all our actions. The second world specifically
    # changes the path of a contested unit, rather than an unrelated distant one.
    primary = greedy if _valid(state, side, greedy) else plans[0][0]
    reach = [0.] * N
    for pos, cargo, kind in state.workers[1 - side].values():
        for q in (pos,) + NB4[pos]:
            reach[q] = max(reach[q], 2. + min(4., cargo / 45))
    alt, best = None, -_INF
    top = plans[0][1]
    for action, lp in plans:
        if action == primary:
            continue
        value = lp - top
        for wid, (pos, cargo, kind) in state.workers[side].items():
            if action.get(wid) != primary.get(wid):
                q = move_pos(pos, ACT_TO_IDX[action.get(wid)])
                value += reach[q] * (1. if kind == "COLLECTOR" else .25) - .65
        if value > best:
            best, alt = value, action
    return [primary, alt] if alt is not None and best > -5. else [primary]


def _step(board, side, us, them, cfg):
    return step_state(board, us, them, cfg) if side == 0 else step_state(board, them, us, cfg)


def _economic(board, side, cfg):
    if board.step >= cfg.get("episodeSteps", 300) - 1:
        return board.cash[side] - board.cash[1 - side]
    return heuristic_value_diff(board, side, cfg)


def _batch(states, known, cfg):
    views, planes = [], []
    for s in states:
        players = s.to_players()
        for side in (0, 1):
            view = dict(player=side, step=s.step, players=players, carbon=s.carbon,
                        trees={}, remainingOverageTime=5.)
            views.append(view)
            planes.append(encode_planes(view, s.carbon, known, None, cfg))
    return views, np.stack(planes)


def _roll(states, known, cfg):
    views, inputs = _batch(states, known, cfg)
    mv, rc, _ = _LIGHT_NET.forward_batch(inputs)
    orders = [decode_actions(view, mv[i], rc[i], cfg) for i, view in enumerate(views)]
    return [step_state(s, orders[i * 2], orders[i * 2 + 1], cfg) for i, s in enumerate(states)]


def _leaf(states, known, cfg, side):
    _, inputs = _batch(states, known, cfg)
    _, _, value = _R2.forward_batch(inputs)
    v = 3000 * np.clip(value[:, 1], -2.3, 2.3) + 600 * np.tanh(value[:, 0] * .5)
    return (v[side::2] - v[1 - side::2]) * .5


def _paired(values, n):
    # Centre each response on the *same* response to plan zero. Penalise
    # downside relative to that baseline, not a global bad board position.
    result = []
    for j in range(0, len(values), n):
        a = values[j] - values[0]
        if n == 1:
            result.append(a)
        else:
            b = values[j + 1] - values[1]
            result.append(.57 * a + .28 * b + .15 * min(a, b))
    return result


def _choose(obs, opp, bel, known, logits, cfg, start):
    side = obs["player"]
    board = SimState.from_obs(obs, bel)
    left = cfg.get("episodeSteps", 300) - 1 - board.step
    mv, rc, emv, erc = logits
    mine = decode_actions(obs, mv, rc, cfg)
    theirs = decode_actions(opp, emv, erc, cfg)
    plans = _plans(board, side, mv, rc, theirs, cfg, 14)
    if not plans:
        return mine
    enemy = _plans(board, 1 - side, emv, erc, mine, cfg, 9)
    replies = _replies(enemy, theirs, board, 1 - side) if enemy else [theirs]
    if not _valid(board, side, mine):
        mine = plans[0][0]
    # Keep a legal network anchor and avoid over-counting close alternatives.
    peak = plans[0][1]
    options = [(mine, 0.)] + [(a, min(0., score - peak)) for a, score in plans if a != mine]
    if len(options) == 1 or _CLOCK() - start > .46:
        return mine
    n = len(replies)
    _S_STATS["searched"] += 1
    _S_STATS["alternatives"] += n - 1
    states = [_step(board, side, a, b, cfg) for a, _ in options for b in replies]
    indices = list(range(len(options)))
    first = _paired([_economic(s, side, cfg) for s in states], n)
    score = first
    depth = 1
    while depth < min(left, 6) and _CLOCK() - start < .385:
        cap = 6 if depth == 1 else 4 if depth < 3 else 3
        ranks = sorted(range(1, len(indices)),
                       key=lambda j: -score[j] - 11 * options[indices[j]][1])
        keep = [0] + ranks[:cap - 1]
        states = _roll([states[j * n + k] for j in keep for k in range(n)], known, cfg)
        indices = [indices[j] for j in keep]
        depth += 1
        score = _paired([_economic(s, side, cfg) for s in states], n)
    if depth < left and len(states) <= 8 and _CLOCK() - start < .42:
        net = _paired(_leaf(states, known, cfg, side), n)
        weight = .33 * min(1., (left - depth) / 14.)
        score = [(1. - weight) * v + weight * float(nn) for v, nn in zip(score, net)]
    _S_STATS["depth"] += depth
    if depth == left:
        utility = score
    else:
        utility = [.86 * val + .14 * first[i] + 12 * options[i][1] for val, i in zip(score, indices)]
    winner = max(range(len(utility)), key=utility.__getitem__)
    if utility[winner] <= (0. if depth == left else 10.):
        return mine
    _S_STATS["changed"] += 1
    return options[indices[winner]][0]


# Warm the exact root batch and common branch shapes during initialisation.
_NET.forward_batch(np.zeros((4, 56, SIZE, SIZE), dtype=np.float32))
_R2.forward_batch(np.zeros((12, 56, SIZE, SIZE), dtype=np.float32))
_LIGHT_NET.forward_batch(np.zeros((24, 56, SIZE, SIZE), dtype=np.float32))
for _var in ("_W_B85", "_W_B85_2", "_W_B85_3", "_W_B85_light", "_NNUE_B85"):
    globals().pop(_var, None)
gc.collect()


def agent(observation, configuration=None):
    global _TRACKER, _HIST
    start = _CLOCK()
    cfg = configuration or DEFAULT_CFG
    me = int(observation["player"])
    if _TRACKER is None or observation["step"] == 0 or _TRACKER.me != me:
        bases = [int(b) for p in observation["players"] for b in p[1].values()]
        _TRACKER = BeliefTracker(me, bases)
        _HIST = HistoryTracker()
        for key in _S_STATS:
            _S_STATS[key] = 0
    bel, known = _TRACKER.update(observation)
    mine, theirs, opp = encode_root_pair(observation, bel, known, _HIST, cfg)
    return _choose(observation, opp, bel, known, _root_logits(observation, opp, mine, theirs), cfg, start)

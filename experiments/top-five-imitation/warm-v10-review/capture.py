"""Compare the planter's original order with taking a nearby producing tree."""
_SEIZE_MOVES = (None, 'UP', 'RIGHT', 'DOWN', 'LEFT')
_SEIZE_LAND = [[(p//15 + dy) % 15 * 15 + (p%15 + dx) % 15
                for dy, dx in ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1))] for p in range(225)]


def _seize_distance(p, q):
    y, x = abs(p//15 - q//15), abs(p%15 - q%15)
    return min(y, 15-y) + min(x, 15-x)


def _seize_offer(obs, cfg, acts):
    side = obs['player']
    own, enemy = obs['players'][side], obs['players'][1-side]
    if not enemy[3] or not own[2]:
        return None
    price = cfg.get('seizeCost', 20.)
    homes = set(own[1].values()) | set(enemy[1].values())
    cash = own[0] - sum(cfg.get('recCollectorCost' if acts[k] == 'RECCOLLECTOR' else 'recPlanterCost', 30)
                         for k in own[1] if k in acts)
    if cash < price:
        return None
    at = {pos: (tid, age) for tid, (pos, age) in enemy[3].items()}
    own_trees = {pos for pos, _ in own[3].values()}
    orders = {k: _SEIZE_LAND[p][_SEIZE_MOVES.index(acts.get(k))] for k, (p, _, _) in own[2].items()}
    births = {pos for k, pos in own[1].items() if k in acts}
    best = None
    for uid, (p, _, role) in own[2].items():
        if role != 'PLANTER':
            continue
        old = orders[uid]
        if old in at:
            # Preserve an existing capture or a move towards another target tree.
            continue
        # Reroute a purchase, or secure the tree already under this planter.
        buying = old == p and p not in homes and p not in own_trees and p not in at
        if not buying and p not in at:
            continue
        blocked = {q for k, q in orders.items() if k != uid} | births
        for a, q in enumerate(_SEIZE_LAND[p]):
            if q not in at or q in blocked or (p in at and a):
                continue
            tid, age = at[q]
            life = min(cfg.get('treeLifespan', 50)-age, cfg.get('episodeSteps', 300)-1-obs['step']) - bool(a)
            rate = obs.get('trees', {}).get(tid, [None, 0])[1]
            threat = min((_seize_distance(q, pos) for pos, _, _ in enemy[2].values()), default=15)
            if life < 3 or threat <= 1 + bool(a):
                continue
            # Cap extrapolation of the tree's last reported income. A capture transfers
            # future income from the opponent, so both sides enter the margin estimate.
            swing = 2 * rate * min(life, 10) - price
            if swing < (35 if a else 20):
                continue
            if best is None or swing > best[0]:
                best = (swing, uid, a, q, buying)
    return best


def _seize_action(obs, cfg, acts):
    offer = _seize_offer(obs, cfg, acts)
    if offer is None:
        return acts
    _, uid, a, _, _ = offer
    changed = dict(acts)
    if a:
        changed[uid] = _SEIZE_MOVES[a]
    else:
        changed.pop(uid, None)
    return changed

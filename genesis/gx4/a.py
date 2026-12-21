"""Recovery option and symmetric insolvency pricing in the X2 refinement."""


def _x4_reserve(b, s, plans, lp, cfg, left):
    if left < 26 or b.trees[s] or len(b.workers[s]) >= 6:
        return set()
    rec = cfg.get('recCollectorCost', 30.)
    seed = cfg.get('plantCost', 20.)
    cost = {'RECCOLLECTOR': rec, 'RECPLANTER': cfg.get('recPlanterCost', 30.), None: 0.}
    bids = tuple(b.bases[s])
    cash = b.cash[s]

    def spare(a):
        return cash - sum(cost[a.get(uid)] for uid in bids)

    if spare(plans[0]) >= seed:
        return set()
    # A budget-neutral swap and a single-hire variant can be absent even
    # from the unpruned network beam. Keep the other workers in formation.
    for uid in bids:
        if uid not in plans[0]:
            continue
        alt = dict(plans[0])
        del alt[uid]
        variants = [(alt, -1.8)]
        if plans[0][uid] == 'RECPLANTER':
            variants.append(({**plans[0], uid: 'RECCOLLECTOR'}, -2.2))
        for a, prior in variants:
            if a not in plans and spare(a) >= 0:
                plans.append(a)
                lp.append(prior)
    return {j for j, a in enumerate(plans) if j and spare(a) >= seed}


def _x4_keep(order, indices, protected):
    # Index 0 is always the reference joint action.
    if protected and len(indices) > 1 and not any(i in protected for i in indices):
        k = next((i for i in order if i in protected), None)
        if k is not None:
            indices[-1] = k
    return indices


def _x4_recovery(states, s, cfg, values):
    rem = cfg.get('episodeSteps', 300) - 1 - states[0].step
    if rem < 6:
        return values
    rec = cfg.get('recCollectorCost', 30.)
    minimum = min(cfg.get('plantCost', 20.), cfg.get('seizeCost', 20.), rec)

    def penalty(b, i):
        if b.trees[i] or b.cash[i] >= rec:
            return 0
        if not b.workers[i]:
            return 480
        n = sum(k == 'COLLECTOR' for p, c, k in b.workers[i].values())
        if n == 0:
            return 480 if b.cash[i] < minimum else 30
        return 36 if n == 1 and b.cash[i] < minimum else 0

    out = np.asarray(values, dtype=float).copy()
    for j, b in enumerate(states):
        me, them = penalty(b, s), penalty(b, 1-s)
        if me == them == 480:
            # No live income for either side. Do not value stranded planters.
            out[j] = b.cash[s] - b.cash[1-s]
        else:
            out[j] += min(1., rem / 45.) * (them - me)
    return out

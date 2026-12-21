"""Competition for remaining carbon, seizure exposure, and endgame delivery."""


def _x4_realizable(b, side, cfg, rem):
    life = cfg.get('treeLifespan', 50)
    rate = cfg.get('cellAbsorptionRate', .0375)
    demand = [0] * N
    trees = [(i, p, min(rem, life-age)) for i in (0, 1)
             for p, age in b.trees[i].values() if age < life]
    for i, p, n in trees:
        for q in NB4[p]:
            demand[q] += 1
    cols = [[(p, c) for p, c, k in w.values() if k == 'COLLECTOR'] for w in b.workers]
    stems = [[p for p, _, k in w.values() if k == 'PLANTER'] for w in b.workers]
    value = 0.
    for i, p, n in trees:
        # A contesting planter must arrive, then stand still for one turn.
        threat = min((RING_DIST[q][p] for q in stems[1-i]), default=15)
        cover = min((RING_DIST[q][p] for q, c in cols[i] if c < 25), default=15)
        exposed = threat < cover and threat < 5 and threat < n
        if exposed:
            n = min(n, 3*threat + 3)
        v = sum(b.carbon[q] * (1. - (1.-rate*demand[q])**n) / demand[q] for q in NB4[p])
        value += (1 if i == side else -1) * v * (.60 if exposed else .88)
    if rem > 50:
        return value
    value += b.cash[side] - b.cash[1-side]
    for i in (0, 1):
        homes = b.bases[i].values()
        for p, cargo in cols[i]:
            if cargo <= 0:
                continue
            d = min(RING_DIST[p][h] for h in homes)
            if d > rem:
                continue
            # A home collision still pays the base. For earlier cells check
            # the number of viable exits with the time remaining.
            chance = 1.
            if d > 1:
                options = [q for q in NB4[p] if min(RING_DIST[q][h] for h in homes) < rem]
                blockers = [r for r, c in cols[1-i] if c <= cargo and RING_DIST[r][p] <= 3]
                safe = sum(not any(RING_DIST[r][q] <= 1 for r in blockers) for q in options)
                chance -= .013*(d-1) + (.46 if not safe else .10 if safe < len(options) else 0.)
            value += (1 if i == side else -1) * cargo * chance
    return value


def _x4_assets(states, side, cfg, values):
    rem = cfg.get('episodeSteps', 300)-1-states[0].step
    if rem <= 0:
        return values
    value = np.array([_x4_realizable(b, side, cfg, rem) for b in states])
    if rem > 50:
        # Only nudge the relative rank. The simulator already charged
        # planting and seizure, including failed purchases and inflation.
        return values + .18*(value-value.mean())
    alpha = .20 if rem > 24 else .44 if rem > 12 else .69 if rem > 5 else .93
    return (1.-alpha)*np.asarray(values) + alpha*value


def _x4_close(ob, cfg, a):
    if ob['step'] != cfg.get('episodeSteps', 300)-2:
        return a
    _, bases, workers, _ = ob['players'][ob['player']]
    a = dict(a)
    for uid in bases:
        a.pop(uid, None)
    for uid, (p, cargo, kind) in workers.items():
        if kind == 'COLLECTOR' and cargo > 0:
            for d in range(1, 5):
                if move_pos(p, d) in bases.values():
                    a[uid] = ACTIONS[d]
                    break
    return a

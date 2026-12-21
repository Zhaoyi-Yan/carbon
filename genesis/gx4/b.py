"""One joint lane counterproposal and a regularised simultaneous game."""


def _x4_reply(b, s, plans, replies, weights, emv, erc, cfg):
    # A single legal response for every row. No access to the chosen move.
    home = set(b.bases[s].values())
    voters = plans[:8]
    votes = {}
    for a in voters:
        for q, cargo, kind in _destinations(b, s, a):
            if q not in home and (cargo >= 25 or kind == 'PLANTER'):
                votes.setdefault(q, []).append(cargo if kind == 'COLLECTOR' else 16.)
    if not votes:
        return replies, weights
    pressure = emv.copy()
    touched = False
    for p, load, k in b.workers[1-s].values():
        if k != 'COLLECTOR':
            continue
        for d in range(5):
            q = move_pos(p, d)
            hits = [v for v in votes.get(q, ()) if v > load]
            if hits:
                touched = True
                pressure[d, p] += min(8., 1.8 + (len(hits)/len(voters))**.5 * max(hits)/19.)
    if not touched:
        return replies, weights
    for a, _ in _plans(b, 1-s, pressure, erc, plans[0], cfg, 5):
        if a in replies:
            continue
        if any(load < max(votes.get(q, (-1.,))) for q, load, k in
               _destinations(b, 1-s, a) if k == 'COLLECTOR'):
            return replies + [a], np.r_[.92*weights, .08]
    return replies, weights


def _x4_matrix(values, prior):
    m = len(prior)
    u = np.asarray(values, dtype=float).reshape(-1, m)
    if m == 1 or len(u) < 2:
        return u[:, 0] - u[0, 0]
    # Preserve column effects in the opponent's payoff. Subtract only a
    # global offset until the shared adversarial distribution is fixed.
    u = u - u.mean()
    rx, ry = np.zeros(len(u)), np.zeros(m)
    x = np.full(len(u), 1./len(u))
    y = prior
    total = np.zeros(m)
    for t in range(1, 17):
        ux, uy = u @ y, x @ u
        val = x @ ux
        rx = np.maximum(0., rx + ux - val)
        ry = np.maximum(0., ry + val - uy)
        sx, sy = rx.sum(), ry.sum()
        if sx > 1.e-8:
            x = rx / sx
        if sy > 1.e-8:
            y = ry / sy
        total += t*y
    mass = .61*prior + .39*total/136.
    return (u-u[:1]) @ mass

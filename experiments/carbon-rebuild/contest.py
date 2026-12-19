# Shared between offline training and gameplay. Only public unit positions,
# ages, balances, previous positions, and distances are used. No map carbon.
def contest_features(players, side, left, previous):
    ally, rival = players[side], players[1 - side]
    ours, theirs = ally[2], rival[2]
    if not ours or not theirs:
        return [], []
    home, away = tuple(ally[1].values()), tuple(rival[1].values())
    trees = {p: age for p, age in ally[3].values()}
    hostile = {p: age for p, age in rival[3].values()}
    occupied = {w[0] for w in ours.values()}
    ids, rows = [], []
    for wid, (pos, load, kind) in ours.items():
        rd = RING_DIST[pos]
        nearby = [entry for entry in theirs.values() if rd[entry[0]] <= 3]
        if not nearby or min(rd[e[0]] for e in nearby) > 2:
            continue
        ids.append(wid)
        old = previous.get(wid, pos)
        d0 = min(rd[b] for b in home)
        prefix = (kind == 'COLLECTOR', load == 0, min(2., load/200), d0 / 7,
                  left <= d0 + 2, min(1., left/40), min(1., ally[0]/65),
                  pos in trees, pos in hostile, old == pos)
        unit = []
        for a in range(5):
            q = move_pos(pos, a)
            dist = RING_DIST[q]
            d = min(dist[b] for b in home)
            hunters = [dist[p] for p, c, k in nearby if k == 'COLLECTOR' and c < load]
            equal = [dist[p] for p, c, k in nearby if k == 'COLLECTOR' and c == load]
            prey = [(dist[p], c) for p, c, k in nearby if k == 'COLLECTOR' and c > load]
            planters = [dist[p] for p, c, k in nearby if k == 'PLANTER']
            change = (a == 0, q == old, RING_DIST[old][q] == 2, d - d0,
                      d == 0, d > left - 1, q in away, q in occupied and q != pos,
                      q in trees, q in hostile, sum(v in hostile for v in NB4[q]),
                      sum(v in trees for v in NB4[q]),
                      sum(v in occupied for v in NB4[q]) / 4.,
                      min(hunters, default=4) / 4., 0 in hunters, 1 in hunters,
                      min(equal, default=4) / 4., 0 in equal, 1 in equal,
                      min(planters, default=4) / 4., 0 in planters, 1 in planters,
                      min((v for v, _ in prey), default=4) / 4.,
                      max((min(2., c/200) for v, c in prey if not v), default=0.),
                      max((min(2., c/200) for v, c in prey if v == 1), default=0.),
                      min((dist[v] for v in hostile), default=10) / 10.,
                      min(dist[v] for v in away) / 10.)
            unit.append(prefix + change)
        rows.append(unit)
    return ids, rows

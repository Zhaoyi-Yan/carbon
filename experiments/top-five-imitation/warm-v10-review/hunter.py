"""One optional low-cargo interception proposal. All original v10 evaluators remain in use."""
def _hunter_context(mine, rival):
    targets = [p for p,c,kind in rival[2].values() if kind == 'COLLECTOR' and c >= 100]
    if not targets:
        return []
    return [(uid,p) for uid,(p,c,kind) in mine[2].items() if kind == 'COLLECTOR' and c <= 32
            and _CT_DIST[p, targets].min() <= 3]


def _hunter_offer(obs, action, fixed, hints, previous):
    side, turn = obs['player'], obs['step']
    if not hints or turn < 12 or turn > 270:
        return None
    own, foe = obs['players'][side], obs['players'][1-side]
    home = set(own[1].values()) | set(foe[1].values())
    destinations = {uid:int(_CT_STEP[p, WIDX.get(action.get(uid), 0)]) for uid,(p,_,_) in own[2].items()}
    births = {p for uid,p in own[1].items() if uid in action}
    prior = previous[1-side][2] if previous is not None else {}
    target_forecasts = []
    for key, (p,c,kind) in foe[2].items():
        if c < 100 or kind != 'COLLECTOR':
            continue
        cells = _CT_STEP[p]
        # Common comparison across actions: carry momentum and move towards a home.
        d = _CT_DIST[cells][:, list(foe[1].values())].min(1)
        old = prior.get(key, (p,))[0]
        direction = np.flatnonzero(_CT_STEP[old] == p)
        mass = .7*(d[0]-d).astype(float)
        if len(direction):
            mass[direction[0]] += .65
        mass = np.exp(mass - mass.max())
        target_forecasts.append((cells, mass/mass.sum(), min(c,320)))
    reach = None
    for uid, logits in hints.items():
        if uid in fixed or uid not in destinations:
            continue
        old_a = WIDX.get(action.get(uid), 0)
        a = int(np.argmax(logits))
        if a == old_a or logits[a] - logits[old_a] < .40:
            continue
        pos, load, _ = own[2][uid]
        old, dest = destinations[uid], int(_CT_STEP[pos,a])
        if old in home or dest in home or dest in births or any(q in (old,dest) for k,q in destinations.items() if k!=uid):
            continue
        if any(kind=='COLLECTOR' and c<=load and _CT_DIST[p,dest]<=1 for p,c,kind in foe[2].values()):
            continue
        def worth(q):
            val = 0.
            for cells, chance, cargo in target_forecasts:
                distances = _CT_DIST[q,cells]
                pressure = (distances==0).astype(float) + .32*(distances==1) + .10*(distances==2)
                val += cargo * float(chance @ pressure)
            return val
        gain = worth(dest)-worth(old)
        if old_a == 0:
            gain -= .30 * max(0., float(obs['carbon'][pos]))
        if gain >= 8 and (reach is None or gain > reach[0]):
            reach = gain, uid, a
    if reach is None:
        return None
    _, uid, a = reach
    proposal = dict(action)
    if a:
        proposal[uid] = WACT[a]
    else:
        proposal.pop(uid,None)
    return proposal

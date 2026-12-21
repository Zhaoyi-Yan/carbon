def _x5_press(ctx):
    """Choose one light runner to contest the other side's most valuable lane."""
    st, opp = ctx.st, 1-ctx.side
    if ctx.rem < 4 or len(ctx.carts) < 3 or st.step < 17:
        return
    if ctx.cash < 30 and len(ctx.trees) <= 1:
        return
    away = ctx.away
    foe_trees = sum(t.owner == opp and t.age < 46 for t in st.trees)
    stressed = foe_trees <= 2 and st.cash[opp] < 80
    # Infer demand up to three plies ahead. Ignore an enemy home itself:
    # a collision there still credits that enemy's account.
    targets = {}
    for w in ctx.enemies:
        if w.is_collector:
            if w.cargo < (20 if stressed else 63) or away[w.pos] <= 1:
                continue
            scale = min(2., w.cargo/85.)*(1.4 if stressed else 1.)
        else:
            if not stressed or len(ctx.enemies)-len(ctx.foes) > 1:
                continue
            scale = 1.3
        r, c = divmod(w.pos, SIZE)
        probs = np.exp(_log_softmax_1d(ctx.ow[:, r, c].astype(float)))
        wave = {w.pos: 1.}
        for t in range(1, 4 if w.is_collector else 2):
            frontier = {}
            for p, mass in wave.items():
                paths = [q for q in QUAD_TUP[p] if away[q] < away[p]]
                for j, q in enumerate(MOVE_TUP[p]):
                    if not away[q] or not ctx.home[q]:
                        continue
                    share = (1./max(1, len(paths))) if q in paths else 0.
                    if t == 1:
                        share = (.58*float(probs[j])+.42*share if w.is_collector else float(probs[j]))
                    if share > .01:
                        frontier[q] = frontier.get(q, 0.) + mass*share
            for q, prob in frontier.items():
                targets.setdefault(q, []).append((t, scale*prob/t, w))
            wave = frontier
    if not targets:
        return
    best = None
    for w in ctx.carts:
        if w.cargo > 9:
            continue
        bids = {}
        for q in MOVE_TUP[w.pos]:
            if not away[q] or not ctx.home[q]:
                continue
            v = 0.
            for cell, events in targets.items():
                d = DIST_TUP[q][cell]
                if d <= 2:
                    v += sum(weight*(1. if d == t-1 else .53) for t, weight, _ in events if d < t)
            v -= .5*ctx.danger(q, w.cargo) + (.23 if q == w.pos and st.carbon[q] > 9 else 0.)
            bids[q] = v
        if bids and (best is None or max(bids.values()) > best[0]):
            best = (max(bids.values()), w, bids)
    if not best or best[0] < .22:
        return
    _, scout, bids = best
    mw = ctx.mw.copy()
    r, c = divmod(scout.pos, SIZE)
    for j, q in enumerate(MOVE_TUP[scout.pos]):
        mw[j, r, c] += min(7., 6.*bids.get(q, -1.))
    ctx.propose(mw)
    def score(world, live):
        runner = live.get(scout.wid)
        if not runner:
            return -.035
        cell = runner.pos
        value = .058*min(1., bids.get(cell, 0.))
        for t, _, enemy in targets.get(cell, ()):
            if t == 1 and enemy.wid not in live and not any(u.pos == cell and u.owner == opp for u in live.values()):
                value += .08
        return min(.13, value)
    ctx.raters.append(score)

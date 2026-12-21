def _x5_rescue(ctx):
    """Pick one solvent return route before the last income source disappears."""
    st, s, home = ctx.st, ctx.side, ctx.home
    if ctx.rem < 24 or st.step < 9:
        return
    steal = [e.pos for e in ctx.enemies if not e.is_collector]
    reliable = sum(t.age < ctx.bot.sim.tree_lifespan-5 and
                   all(DIST_TUP[p][t.pos] > 2 for p in steal) for t in ctx.trees)
    if reliable > 1 or (ctx.cash >= 88 and (ctx.plants or reliable)):
        return
    urgency = max(.0, 1.-ctx.cash/90.)*(1. if not reliable else .55)
    if ctx.total > 190 and ctx.cash < 55:
        urgency = max(urgency, .82)
    income = max(0., 50.-ctx.cash)
    # A single courier funds the next hire. Let the rest continue collecting.
    # Check an exit on the second turn as well as occupancy on this one.
    candidate = None
    for w in ctx.carts:
        if w.cargo < 8 or home[w.pos] == 0:
            continue
        load, origin = w.cargo, w.pos
        enemies = [e.pos for e in ctx.foes if e.cargo <= load]
        options = {}
        for d, q in enumerate(MOVE_TUP[origin]):
            if ctx.away[q] == 0:
                continue
            risk = ctx.danger(q, load)
            risk2 = 0.
            if home[q] > 1:
                exits = [p for p in QUAD_TUP[q] if home[p] < home[q]]
                risk2 = min((sum(DIST_TUP[p][e] <= 2 for e in enemies) for p in exits), default=2)
            options[q] = (int(home[origin])-int(home[q]) - 4.8*risk - .40*min(risk2, 2)
                          + .8*int(home[q] == 0))
        if not options:
            continue
        key = (max(options.values()) - int(home[origin]) + 2.3*min(1., load/max(12., income)))
        if candidate is None or key > candidate[0]:
            candidate = (key, w, options)
    mw, mb = ctx.mw.copy(), ctx.mb.copy()
    if candidate:
        _, courier, bids = candidate
        r, c = divmod(courier.pos, SIZE)
        for i, q in enumerate(MOVE_TUP[courier.pos]):
            mw[i, r, c] += 5.*urgency*bids.get(q, -2.)
    replace = not ctx.plants and not reliable and len(ctx.carts) >= 2 and ctx.cash >= 30.
    for uid, p in st.bases[s]:
        r, c = divmod(p, SIZE)
        if replace:
            mb[2, r, c] += 6.
        elif ctx.cash < 60 and len(ctx.carts) >= 3 and not reliable and ctx.plants:
            mb[0, r, c] += 4.
    ctx.propose(mw, mb)
    def score(world, live):
        val = 0.
        if candidate:
            unit = live.get(courier.wid)
            if unit:
                val += .081*urgency*bids.get(unit.pos, 0.)
            else:
                val -= .11*urgency
        grove = any(t.owner == s for t in world.trees)
        has_p = any(not u.is_collector and u.owner == s for u in live.values())
        if not grove and not has_p and world.cash[s] < 30:
            val -= .14
        if replace and has_p:
            val += .10
        if ctx.cash < 30 and world.cash[s] >= 30:
            val += .056*urgency
        return max(-.18, min(.18, val))
    ctx.raters.append(score)

def _x5_grow(ctx):
    # Yig-v2 expands the planter workforce before the big 50-100 turn harvest.
    # Bid for a productive site or hire. Only pay for surviving units and actual trees.
    st, s, bot = ctx.st, ctx.side, ctx.bot
    if st.step >= 100:
        return
    col, plan, grove = ctx.goal[:3]
    need = min(1., max(0., grove-len(ctx.trees)))
    lack = min(1., max(0., plan-len(ctx.plants)))
    mw, mb = ctx.mw.copy(), ctx.mb.copy()
    gain = {}
    for w in ctx.plants:
        pos = w.pos
        r, c = divmod(pos, SIZE)
        net = bot._estimates.get(w.wid)
        if net is not None:
            # Retain money for recruiting the next collector on a thin economy.
            urgent = len(ctx.carts) < 3 and ctx.cash-bot._cost < 30 and bool(ctx.trees)
            exposed = any(e.is_collector and DIST_TUP[e.pos][pos] <= 1 for e in ctx.foes)
            value = net - 22*urgent - 34*exposed
            gain[pos] = max(-.09, min(.09, value*.0016))*(.5+.5*need)
            mw[0, r, c] += gain[pos]*60
        profit, target = bot._sites.get(w.wid, (0., None))
        if target is not None and profit > 14. and need and net is not None and net < 12:
            for d, q in enumerate(MOVE_TUP[pos]):
                if DIST_TUP[q][target] < DIST_TUP[pos][target] and q not in ctx.risk:
                    mw[d, r, c] += 2.8*need
    spare = min(1., max(0., col-len(ctx.carts)))
    if len(ctx.carts) < 2 and st.step:
        lack = 0.
    for bid, p in st.bases[s]:
        r, c = divmod(p, SIZE)
        mb[2, r, c] += (4.*lack*need - 2.*(len(ctx.plants) >= plan+.7))
        mb[1, r, c] += 2.*spare
    ctx.propose(mw, mb)
    def score(world, live):
        workers = [u for u in live.values() if u.owner == s]
        nc = sum(u.is_collector for u in workers)
        np_ = len(workers)-nc
        cells = [t.pos for t in world.trees if t.owner == s and t.age == 1]
        paid = sum(gain.get(p, 0.) for p in cells)
        if st.step == 0:
            return .125 if nc == np_ == 1 else 0.
        return (paid + .083*need*min(lack, np_-len(ctx.plants))
                + .032*min(spare, nc-len(ctx.carts))
                - .035*max(0., np_-plan-.6))
    ctx.raters.append(score)

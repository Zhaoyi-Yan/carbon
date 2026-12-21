def _x5_flow(ctx):
    # Dispatch only the most useful near-term deliveries. Compare banking now
    # with one extra harvest at the current cell, in carbon per remaining step.
    if not ctx.carts or ctx.rem <= 19:
        return
    st, s = ctx.st, ctx.side
    _, _, _, receipts, trips, inventory = ctx.goal
    target = max(21., min(132., receipts/max(.75, trips)))
    excess = max(0., ctx.total-inventory)
    demand = max(0., receipts*.52 + excess*.58)
    homes = {p for _, p in st.bases[s]}
    blocked = homes | {t.pos for t in st.trees}
    records = []
    for w in ctx.carts:
        p, c = w.pos, w.cargo
        d = int(ctx.home[p])
        if c < max(12., target*.38) or d < 1:
            continue
        extra = 0. if p in blocked else st.carbon[p]*ctx.bot.cfg.get('initialCollectRate', .3)
        now = c/(d+1)
        wait = (c+extra)/(d+2)
        # Dangerous stationary harvests do not deserve their gross yield.
        delta = now-wait*(1.-ctx.danger(p, c))
        priority = delta + min(10., c/target*4.) - .45*d
        records.append((priority, w, extra, delta))
    if not records:
        return
    mw = ctx.mw.copy()
    rewards = {}
    for rank, (_, w, extra, delta) in enumerate(sorted(records, key=lambda r: -r[0])):
        p, c = w.pos, w.cargo
        r, col = divmod(p, SIZE)
        d = int(ctx.home[p])
        urgency = min(1., demand/max(20., c))
        if delta >= 0. or urgency >= .5:
            demand -= c
        if rank > 2 and c < target*1.3:
            continue
        push = max(0., min(1., .36*urgency + .47*(c/target-.48) + .12*delta))
        gather = min(1., max(0., -delta*.18))*(1.-push)
        bid = {}
        for j, q in enumerate(MOVE_TUP[p]):
            slope = d-int(ctx.home[q])
            val = push*(.92*slope+.45*int(q in homes)) + gather*(j == 0)
            val -= 2.25*ctx.danger(q, c)
            mw[j, r, col] += val*3.8
            bid[q] = val*.047
        rewards[w.wid] = bid
    if not rewards:
        return
    ctx.propose(mw)
    def score(world, live):
        total = 0.
        for uid, bid in rewards.items():
            u = live.get(uid)
            total += bid.get(u.pos, 0.) if u else -.055
        return max(-.12, min(.12, total))
    ctx.raters.append(score)

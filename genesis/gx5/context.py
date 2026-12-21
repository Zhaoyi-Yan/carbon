"""One-turn additions to X4-E. Only the current inferred board and frozen data are used."""


class _X5:
    def __init__(self, bot, st, side, home, away, mw, mb, ow, add, rem):
        self.bot, self.st, self.side = bot, st, side
        self.home, self.away = home, away
        self.mw, self.mb, self.ow, self.add = mw, mb, ow, add
        self.rem, self.cash = rem, st.cash[side]
        self.us = [w for w in st.workers if w.owner == side]
        self.carts = [w for w in self.us if w.is_collector]
        self.plants = [w for w in self.us if not w.is_collector]
        self.enemies = [w for w in st.workers if w.owner != side]
        self.foes = [w for w in self.enemies if w.is_collector]
        self.trees = [t for t in st.trees if t.owner == side and t.age < bot.sim.tree_lifespan]
        self.total = sum(w.cargo for w in self.carts)
        self.raters = []
        self.known = bot.tracker.known
        self.risk = {}
        for e in self.foes:
            r, c = divmod(e.pos, SIZE)
            prob = np.exp(_log_softmax_1d(ow[:, r, c].astype(float)))
            for d, q in enumerate(MOVE_TUP[e.pos]):
                self.risk.setdefault(q, []).append((e.cargo, .8*float(prob[d])+.04))

    def danger(self, q, load):
        if self.home[q] == 0:
            return 0.
        risk = 0.
        for c, p in self.risk.get(q, ()):
            if c <= load:
                risk = 1.-(1.-risk)*(1.-p)
        return risk

    def propose(self, moves, hires=None):
        a, _ = decode_joint_action_v10(self.st, self.side, moves, self.mb if hires is None else hires, self.bot.cfg)
        self.add((a, self.bot._action_logp(self.st, self.side, a, self.mw, self.mb)))

    def price(self, grid, n, prob):
        if not self.raters:
            return np.zeros(n)
        width = len(prob)
        signal = np.zeros((n, width))
        for k, world in enumerate(grid):
            if world.done:
                continue
            live = {w.wid: w for w in world.workers}
            signal[k//width, k%width] = sum(fn(world, live) for fn in self.raters)
        # The original RM+ game still scores the complete replies. Bound
        # the extra preference so a bad move cannot hide a knockout.
        value = signal @ prob
        return np.clip(value-value[0], -.165, .165)

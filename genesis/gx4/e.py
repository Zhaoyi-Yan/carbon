"""X4-E additions to the public Kunlun policy. No copied model weights here."""


def _x4_corridor(bot, st, pid, mw, mb, ow, home, rem):
    """Insert one plan with multiple exits after the predicted reply."""
    enemies = [e for e in st.workers if e.owner != pid and e.is_collector]
    if rem < 3 or home is None or not enemies:
        return None
    move = mw.copy()
    modified = False
    for w in st.workers:
        if w.owner != pid or not w.is_collector or w.cargo < 55 or not 1 < home[w.pos] <= rem:
            continue
        foes = [e for e in enemies if e.cargo <= w.cargo and DIST_TUP[e.pos][w.pos] <= 4]
        if not foes:
            continue
        hit, cut = {}, {}
        for e in foes:
            r, c = divmod(e.pos, SIZE)
            probs = np.exp(_log_softmax_1d(ow[:, r, c].astype(float)))
            block = {}
            for k, p in enumerate(MOVE_TUP[e.pos]):
                mass = .78*probs[k]+.044
                hit[p] = 1.-(1.-hit.get(p, 0.))*(1.-mass)
                for q in MOVE_TUP[p]:
                    block[q] = block.get(q, 0.) + mass
            for q, mass in block.items():
                cut[q] = 1.-(1.-cut.get(q, 0.))*(1.-min(1., mass))
        r, c = divmod(w.pos, SIZE)
        for k, p in enumerate(MOVE_TUP[w.pos]):
            # The runner can choose the second step after observing this turn.
            exits = sorted(0. if home[q] == 0 else cut.get(q, 0.)
                           for q in MOVE_TUP[p] if home[q] < rem-1 and home[q] <= home[p])
            if not exits:
                move[k, r, c] -= 14.
                continue
            block = .8*exits[0] + .2*exits[min(1, len(exits)-1)]
            penalty = hit.get(p, 0.) + .58*block
            move[k, r, c] += .92*(int(home[w.pos])-int(home[p])) - min(9., w.cargo/17.)*penalty
        modified = True
    if modified:
        a, _ = decode_joint_action_v10(st, pid, move, mb, bot.cfg)
        return a, bot._action_logp(st, pid, a, mw, mb)
    return None


def _x4_policies(bot, batch, pid):
    # Identity alone is insufficient as the simulator mutates each state.
    # Clear each entry on first use and check its absolute turn and seat.
    cached = [bot._x4_cache.pop(id(st), None) for st in batch]
    ok = all(v and v[0] is st and v[1] == st.step and v[2] == pid
             for v, st in zip(cached, batch))
    n = len(batch)
    xs = fast_encode_batch_v10(batch if ok else batch+batch,
                               ([1-pid]*n if ok else [pid]*n+[1-pid]*n), _ONES_KNOWN, bot.cfg)
    bot._check_clock(.038)
    mw, _, mb, *_ = bot.rollout_net.forward(xs, need_policy=True, need_value=False, need_carbon=False)
    if ok:
        bot._x4_hits += n
        return [v[3] for v in cached] + list(mw), [v[4] for v in cached] + list(mb)
    return mw, mb

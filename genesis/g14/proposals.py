# One-step assignments. Use the same costs and priors as the original beam.
def _propose14(board, side, items, options, hazard, cfg):
    if not options or not 12 <= board.step < 284:
        return options
    mine = board.workers[side]
    homes = tuple(board.bases[side].values())
    away = tuple(board.bases[1-side].values())
    cargo = [(u,p,c) for u,(p,c,k) in mine.items() if k == 'COLLECTOR']
    ref = options[0][0]
    menu = {u:{a:(bit,lp,cost) for a,bit,lp,attack,cost in choices} for u,choices in items}
    extra = []

    def offer(changes):
        cmd = ref.copy()
        for u,a in changes:
            if a is None:
                cmd.pop(u,None)
            else:
                cmd[u] = a
        if any(cmd == x for x,_ in options+extra):
            return False
        used = hires = 0
        funds, score = board.cash[side], 0.
        for u,choices in menu.items():
            if cmd.get(u) not in choices:
                return False
            bit,lp,price = choices[cmd.get(u)]
            if bit & used or price > funds:
                return False
            used |= bit
            funds -= price
            hires += int(price > 0)
            score += lp
        if hires + len(mine) > cfg.get('workerLimit',10):
            return False
        extra.append((cmd,score))
        return True

    # Test keeping the last hire fee or spending it on a collector.
    if board.cash[side] < cfg.get('recPlanterCost',30) + cfg.get('plantCost',20):
        for uid in board.bases[side]:
            if ref.get(uid) == REC_ACTIONS[2]:
                offer([(uid,None)])
                offer([(uid,REC_ACTIONS[1])])
                break

    def dist(p,bases):
        return min(RING_DIST[p][h] for h in bases)

    # A safe return step and a possible flank move.
    for u,p,c in sorted(cargo,key=lambda x:-x[2]):
        if c < 100 or dist(p,homes) < 2:
            continue
        exits = [(-menu[u][a][1],a,q) for a in menu[u] if a is not None
                 for q in (move_pos(p,ACT_TO_IDX[a]),)
                 if dist(q,homes) < dist(p,homes) and hazard[q] > c]
        made = False
        for _,a,q in sorted(exits):
            made = offer([(u,a)])
            for v,x,y in cargo:
                if y > 10 or RING_DIST[x][q] > 2:
                    continue
                for action in menu[v]:
                    if action is None:
                        continue
                    z = move_pos(x,ACT_TO_IDX[action])
                    if RING_DIST[q][z] == 1 and y <= hazard[z] < _INF:
                        if offer([(u,a),(v,action)]):
                            made = True
                            break
                if made:
                    break
            if made:
                break
        if made:
            break

    # An interception from a nearby light collector.
    bids = []
    for x,c,k in board.workers[1-side].values():
        if k != 'COLLECTOR' or c < 100 or dist(x,away) <= 1:
            continue
        for u,p,y in cargo:
            if y > 10 or RING_DIST[x][p] > 2:
                continue
            for a in menu[u]:
                if a is not None:
                    q = move_pos(p,ACT_TO_IDX[a])
                    if RING_DIST[x][q] == 1 and dist(q,away) < dist(x,away) and hazard[q] >= y:
                        bids.append((c,menu[u][a][1],u,a))
    for _,_,u,a in sorted(bids,reverse=True):
        if offer([(u,a)]):
            break
    if not extra:
        return options
    # Up to three distinct additions before scoring. No protected survival.
    extra.sort(key=lambda x:-x[1])
    extra = extra[:3]
    n = 15-len(extra)
    _G4_TRACE['extra'] += len(extra)
    return options[:n]+extra+options[n:]

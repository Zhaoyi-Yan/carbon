# Orbit-V3: hedge the near-term risk of either side losing a loaded worker.
def _transport_values(boards, side, cfg, start):
    base = _state_values(boards, side, cfg, start)
    left = cfg.get('episodeSteps',300)-1-boards[0].step
    if not _RISK or left <= 3 or _CLOCK()-start > .44:
        return base
    refs, all_x = [], []
    for idx,b in enumerate(boards):
        carriers, rows = _transport_rows(b.to_players(), left)
        all_x.extend(rows)
        refs.extend((idx, min(c,600.)*(1 if i==side else -1)) for i,_,_,c in carriers)
    if not refs:
        return base
    pred = _predict_transport(all_x,_RISK_PARAMS)
    # Incremental downside, not a second full cargo valuation. Exposure is
    # bounded because the V2 value network already reflects average losses.
    discount = pred @ np.asarray([-.62,-.65,-.23,0.,.12,.08],np.float32) - .125
    adj = [0.]*len(boards)
    for (idx, signed), d in zip(refs,discount):
        adj[idx] += signed * max(-.78, min(.07, float(d)))
    scale = min(1.,(left-3)/8)
    return [v + scale * max(-230., min(230., a)) for v,a in zip(base,adj)]


def _lanes(pos, bases, predicted, threats, horizon):
    """Enumerate short transport lanes with a detour allowance. Replan every
    turn. Arriving at either friendly base removes the load from play."""
    dist, advance = _routes(bases)
    beam = [(1.,(pos,))]
    for tick in range(1,horizon+1):
        choices = []
        for w,route in beam:
            p = route[-1]
            if not dist[p]:
                choices.append((w,route))
                continue
            candidates = []
            for q in NB4[p]:
                if q in route or tick + dist[q] > dist[pos]+2:
                    continue
                # The carrier avoids a lane already covered by empty rivals.
                path = 1. if q in advance[p] else .13
                if dist[q] and any(RING_DIST[q][v] <= tick for v in threats):
                    path *= .21 if tick<=2 else .65
                if tick==1 and q==predicted:
                    path *= 4.
                candidates.append((q,path))
            if tick==1 and predicted==p:
                candidates.append((p,.9))
            total = sum(weight for _,weight in candidates)
            for q,weight in candidates:
                choices.append((w*weight/total,route+(q,)))
        beam = sorted(choices,reverse=True)[:8]
    total = sum(w for w,_ in beam)
    return [(w/total,path[1:]) for w,path in beam]


def _screens(lanes, attackers, carrier_home):
    """Find where a guard could meet a chaser before it reaches our courier.
    For each possible courier lane use the earliest reachable threat."""
    tasks = []
    for weight,path in lanes:
        intercept = None
        for tick,q in enumerate(path,1):
            if q in carrier_home:
                break
            distance, foe = min((RING_DIST[q][p],p) for p in attackers)
            if distance<=tick:
                intercept=(tick,q,foe)
                break
        if intercept is None:
            continue
        tick,q,foe = intercept
        # Cover the chaser or its approach; never run into our own courier.
        line = []
        for t in range(1,tick+1):
            cells = {v for v in (q,)+NB4[q] if v!=path[t-1] and
                     RING_DIST[v][foe]<=t and RING_DIST[v][q]<=tick-t+1}
            line.append((cells,path[t-1]))
        tasks.append((weight,line))
    return tasks


def _blocks(lanes, bases):
    # An enemy depot cannot be profitably occupied with an empty collector.
    return [(w,[({q},None) for q in path if q not in bases]) for w,path in lanes]


def _lane_orders(board, side, mine, theirs, mv, guard, left):
    """Choose complementary actions covering different timed paths. Propose
    only legal joint first moves. Subsequent rollout decisions remain free."""
    foe=1-side
    own=board.workers[side]
    helpers=[(wid,p) for wid,(p,c,k) in own.items() if k=='COLLECTOR' and c==0]
    target=side if guard else foe
    orders=mine if guard else theirs
    if not helpers:
        return [],[]
    hostile=set(board.bases[foe].values())
    home=set(board.bases[target].values())
    danger=[p for p,c,k in board.workers[1-target].values() if k=='COLLECTOR' and not c]
    if guard and not danger:
        return [],[]
    targets=sorted(((c,p,wid) for wid,(p,c,k) in board.workers[target].items()
                    if k=='COLLECTOR' and c>=100),reverse=True)
    proposals, incentives = [],[]
    for cargo,p,wid in targets[:3]:
        if min(RING_DIST[p][q] for q in home)<=1:
            continue
        if guard and min(RING_DIST[p][q] for q in danger)>4:
            continue
        nearby=[(u,v) for u,v in helpers if RING_DIST[p][v] <= (4 if guard else 7)]
        if not nearby:
            continue
        guess=move_pos(p,ACT_TO_IDX[orders.get(wid)])
        lanes=_lanes(p,home,guess,danger,min(5,left))
        tasks=_screens(lanes,danger,home) if guard else _blocks(lanes,home)
        if not tasks:
            continue
        opts=[]
        for unit,src in nearby:
            best=float(np.max(mv[:,src]))
            for a,move in enumerate(ACTIONS):
                dst=move_pos(src,a)
                if dst in hostile or (guard and dst==guess):
                    continue
                if a==0 and board.carbon[src]>1.:
                    continue  # staying to collect would remove our lightness
                gains=[]
                for prob,line in tasks:
                    strength=0.
                    for tick,(cells,avoid) in enumerate(line,1):
                        if tick==1 and dst==avoid:
                            break
                        if any(RING_DIST[dst][v]<tick for v in cells):
                            strength=prob*(.82**(tick-1))
                            break
                    gains.append(strength)
                if sum(gains)>.035:
                    gap=max(0.,best-float(mv[a,src]))
                    opts.append((unit,move,gains,gap))
        covered=[0.]*len(tasks)
        action=dict(mine)
        chosen=set()
        # Cap each intervention at two empty collectors. Marginal coverage
        # means the second blocker cannot earn credit twice for the same lane.
        for _ in range(2):
            best=None
            for unit,move,gains,gap in opts:
                if unit in chosen:
                    continue
                marginal=sum(max(0.,x-y) for x,y in zip(gains,covered))
                gain=marginal - .034*gap
                if gain<.105 or (best is not None and gain<=best[0]):
                    continue
                cand=dict(action)
                if move is None:
                    cand.pop(unit,None)
                else:
                    cand[unit]=move
                if _valid(board,side,cand):
                    best=gain,cand,unit,move,gains
            if best is None:
                break
            gain,action,unit,move,gains=best
            chosen.add(unit)
            covered=[max(a,b) for a,b in zip(gains,covered)]
            if action!=mine:
                proposals.append(action)
            incentives.append((unit,move,min(24.,cargo*.085)*gain))
        if len(proposals)>=3:
            break
    return proposals,incentives


def _joint_options(options,board,side,mine,theirs,mv,left):
    incentives=[]
    if left>4:
        for active,guard in ((_BLOCK,False),(_GUARD,True)):
            if not active:
                continue
            extra,bonus=_lane_orders(board,side,mine,theirs,mv,guard,left)
            incentives.extend(bonus)
            for cand in extra:
                if any(a==cand for a,_ in options):
                    continue
                gap=0.
                for wid,(pos,_,_) in board.workers[side].items():
                    if cand.get(wid)!=mine.get(wid):
                        gap+=max(0.,float(mv[ACT_TO_IDX[mine.get(wid)],pos]-mv[ACT_TO_IDX[cand.get(wid)],pos]))
                options.append((cand,-.65*gap))
    def value(action):
        # Only pay once per helper even if several couriers compete for it.
        rewards={}
        for unit,move,x in incentives:
            if action.get(unit)==move:
                rewards[unit]=max(x,rewards.get(unit,0.))
        return min(29.,sum(rewards.values()))
    anchor=value(mine)
    return [value(a)-anchor for a,_ in options]

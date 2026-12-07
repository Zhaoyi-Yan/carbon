"""Bank a loaded adjacent collector when delaying exposes a substantial carried balance."""
_DOCK_MOVES = (None, 'UP', 'RIGHT', 'DOWN', 'LEFT')
_DOCK_LAND = [[(p//15 + dy) % 15 * 15 + (p%15 + dx) % 15
               for dy, dx in ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1))] for p in range(225)]


def _dock_offer(obs, cfg, acts):
    side = obs['player']
    own, foe = obs['players'][side], obs['players'][1-side]
    homes = set(own[1].values())
    recruits = {p for k,p in own[1].items() if k in acts}
    moves = {k: _DOCK_LAND[p][_DOCK_MOVES.index(acts.get(k))] for k,(p,_,_) in own[2].items()}
    turns_left = cfg.get('episodeSteps',300)-1-obs['step']
    best = None
    for uid,(p,cargo,role) in own[2].items():
        if role != 'COLLECTOR' or cargo < 60 or p in homes or moves[uid] in homes:
            continue
        available = [i for i,q in enumerate(_DOCK_LAND[p]) if q in homes and q not in recruits
                     and not any(dst==q for k,dst in moves.items() if k!=uid)]
        if not available:
            continue
        intended = moves[uid]
        threatened = any(role2=='COLLECTOR' and load<=cargo and intended in _DOCK_LAND[pos]
                         for pos,load,role2 in foe[2].values())
        pursuing = any(role2=='COLLECTOR' and load>cargo and intended in _DOCK_LAND[pos]
                       for pos,load,role2 in foe[2].values())
        poor = own[0] < cfg.get('recCollectorCost',30) and len(own[2]) < cfg.get('workerLimit',10)
        if not (turns_left <= 4 or threatened or poor) or (pursuing and turns_left > 1):
            continue
        for a in available:
            if turns_left>1 and any(role2=='COLLECTOR' and load<=cargo and _DOCK_LAND[p][a] in _DOCK_LAND[pos]
                                    for pos,load,role2 in foe[2].values()):
                continue
            if best is None or cargo > best[0]:
                best = (cargo, uid, a)
    return best


def _dock_action(obs, cfg, acts):
    choice = _dock_offer(obs,cfg,acts)
    if choice is None:
        return acts
    _, uid, a = choice
    return dict(acts, **{uid:_DOCK_MOVES[a]})

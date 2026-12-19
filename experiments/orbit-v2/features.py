# Orbit-V2 value features. Expects Orbit's SimState, NB4, NB8 and RING_DIST.
# All board carbon here is the actor's belief or a simulated continuation thereof.
def _asset_pair(s, cfg):
    left = max(0, cfg.get('episodeSteps', 300)-1-s.step)
    lifespan = cfg.get('treeLifespan', 50)
    alive = [dict((q, min(lifespan-a, left)) for q,a in team.values()
                  if a < lifespan) for team in s.trees]
    forest = set(alive[0]) | set(alive[1])
    homes = [tuple(b.values()) for b in s.bases]
    collectors = [[(p,c) for p,c,k in side.values() if k == 'COLLECTOR'] for side in s.workers]
    planters = [[p for p,c,k in side.values() if k == 'PLANTER'] for side in s.workers]
    price = cfg.get('plantCost',20) + cfg.get('plantCostInflationRatio',5) * (
        cfg.get('plantCostInflationBase',1.235) ** len(forest))
    common = [left/299, min(1.,left/60), min(1.,left/15), min(1.,s.step/40),
              min(price/150,3.), sum(s.carbon)/5000]
    rows = []
    for i in range(2):
        j = 1-i
        cash = s.cash[i]
        own, opp = collectors[i], collectors[j]
        stems, rivals = planters[i], planters[j]
        trees, hostile = alive[i], alive[j]
        # The win head sees the full current margin separately. Clip liquidity
        # here so large leads are not extrapolated into permanent income rates.
        f = common + [min(cash/30,1.),min(cash/180,1.), min(cash/500,1.),
                      len(own)/8, len(stems)/3, len(trees)/6,
                      min(1., cash/max(1.,price)) if trees else min(1.,cash/20)]
        empty = load = straight = due = threatened = trapped = toll = escape = 0.
        bank = heavy = near = reach = waiting = close = distant = 0.
        for p,c in own:
            dist = RING_DIST[p]
            home = min(dist[b] for b in homes[i])
            waiting += s.carbon[p]
            reach += max(s.carbon[q] for q in NB4[p])
            distant += home
            if c <= .001:
                empty += 1
                close += any(dist[q] <= 2 and w > 50 for q,w in opp)
                continue
            load += c
            heavy += (c >= 100)
            near += (home <= 2)
            if home > left:
                continue
            bank += c
            straight += c * (.91**home)
            due += c if home <= 3 else 0.
            attackers = [q for q,w in opp if w <= c and dist[q] <= 2]
            if attackers:
                threatened += c
                if any(dist[q] <= 1 for q in attackers):
                    trapped += c
                if any(min(RING_DIST[v][b] for b in homes[i]) < home and
                       all(RING_DIST[v][q] > 1 for q in attackers) for v in NB4[p]):
                    escape += c
            toll += c * sum(q in hostile for q in (p,) + NB8[p])
        f += [empty/5, close/2, load/500, bank/500, straight/500, due/350,
              heavy/3, near/4, threatened/300, trapped/250, escape/250, toll/300,
              waiting/160, reach/360, distant/40]
        # Estimate monetisable reserves at three horizons, separately exposing
        # those accessible to an opposing planter and those being defended.
        life = stock = short = long = risk = guarded = feeding = expiring = 0.
        for pos,ttl in trees.items():
            dist = RING_DIST[pos]
            local = sum(s.carbon[q] for q in NB4[pos] if q not in forest)
            life += ttl
            expiring += ttl <= 5
            stock += local
            short += local * (1.-.9625**min(10,ttl))
            future = local * (1.-.9625**ttl)
            long += future
            invader = min((dist[q] for q in rivals),default=20)
            if invader <= 3 and invader < ttl:
                risk += future
                if any(dist[q] <= invader for q,c in own if c <= 1.):
                    guarded += future
            feeding += sum(c for q,c in opp if q == pos or q in NB8[pos])
        f += [life/180,stock/700,short/200,long/400,risk/240,
              guarded/240,feeding/300,expiring/3]
        capture = accessible = nursery = exposed = 0.
        for p in stems:
            dist = RING_DIST[p]
            capture += hostile.get(p,0)
            accessible += max((age for q,age in hostile.items() if dist[q]<=2),default=0.)
            if p not in forest and p not in homes[i] and p not in homes[j]:
                nursery += sum(s.carbon[q] for q in NB4[p])
            exposed += any(dist[q]<=1 for q,c in opp)
        f += [capture/40,accessible/70,nursery/240,exposed/2]
        rows.append(f)
    return rows

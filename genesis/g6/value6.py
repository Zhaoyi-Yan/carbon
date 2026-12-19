"""G6 estimates who can contest a tree and which cargo has a safe homeward step."""


def _g6_extra(b,side,left):
    # Relative features are in approximate cash units. The two seats see
    # exactly the same hypothesized carbon in the search.
    crew=[[(p,c) for p,c,k in team.values() if k=='COLLECTOR'] for team in b.workers]
    planters=[[p for p,c,k in team.values() if k=='PLANTER'] for team in b.workers]
    scores=[]
    for s in (side,1-side):
        foes=crew[1-s]
        homes=tuple(b.bases[s].values())
        exposed=blocked=secured=ready=deliverable=lost=0.
        for p,age in b.trees[s].values():
            life=min(left,50-age)
            if life<=0:
                continue
            d=RING_DIST[p]
            take=min((d[q]+1 for q in planters[1-s]),default=99)
            defend=min((d[q] for q,c in crew[s] if c<=6),default=99)
            pool=sum(b.carbon[q] for q in NB4[p])
            remaining=pool*(1.-.9625**life)
            if take<life and take<=7:
                if defend<=take:
                    secured+=remaining
                else:
                    exposed+=pool*(.9625**take-.9625**life)
            else:
                ready+=pool*(1.-.9625**min(12,life))
        for p,c in crew[s]:
            if c<=0:
                continue
            dist=min(RING_DIST[p][h] for h in homes)
            if dist>left:
                continue
            nearby=[a for a,w in foes if w<=c and RING_DIST[p][a]<=2]
            if nearby:
                escape=sum(min(RING_DIST[q][h] for h in homes)<dist and
                           all(RING_DIST[q][a]>1 for a in nearby) for q in NB4[p])
                if not escape:
                    blocked+=c
                if all(any(RING_DIST[q][a]<=1 for a in nearby) for q in NB4[p]):
                    lost+=c
            if dist<=3 and not nearby:
                deliverable+=c
        scores.append((exposed,secured,ready,blocked,deliverable,lost))
    return np.subtract(*scores)


def _g6_inputs(states,side,cfg,network):
    cash,base,x=_g4_features(states,side,cfg,network)
    left=cfg.get('episodeSteps',300)-1-states[0].step
    extra=np.asarray([_g6_extra(b,side,left) for b in states])
    return cash,base,np.column_stack((x,extra))


def _g6_score(states,side,cfg,network,coeff):
    left=cfg.get('episodeSteps',300)-1-states[0].step
    if left<=0:
        return np.array([b.cash[side]-b.cash[1-side] for b in states])
    cash,base,x=_g6_inputs(states,side,cfg,network)
    gate=min(1.,max(0.,(left-2)/10))
    return base+np.clip(x@coeff,-160.,160.)*gate

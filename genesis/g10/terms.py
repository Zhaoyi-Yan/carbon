def _g10_terms(s,own,opp,homes,stems,trees,hostile,forest,left):
    # Tree values are local and discounted to the current horizon. Cargo is
    # also distinguished by spare turns after the next delivery.
    c=s.carbon
    safe=stuck=clear=slack=short=turns=0.
    for p,b in own:
        d=RING_DIST[p]
        h=min(d[q] for q in homes)
        if b<=0 or h>left:
            continue
        near=[q for q,a in opp if a<=b and d[q]<=2]
        if not near or h<2:
            clear+=b
        elif any(min(RING_DIST[u][q] for q in homes)<h and
                 all(RING_DIST[u][a]>1 for a in near) for u in NB4[p]):
            safe+=b
        else:
            stuck+=b
        slack+=min(1.,(left-h)/12)
        turns+=b/(1+h)
        short+=b*(left-h<4)
    unclaimed=harvest=clash=live=0.
    for p,ttl in trees.items():
        for q in NB4[p]:
            if q in forest or c[q]<=0:
                continue
            k=sum(u in forest for u in NB4[q])
            income=c[q]*(1.-(1.-.0375*k)**min(30,ttl))/k
            harvest+=income
            if k>1:
                clash+=income
            if ttl>=15:
                live+=income
    for p in stems:
        if p not in forest and p not in homes:
            unclaimed+=sum(c[q] for q in NB4[p] if q not in forest and not any(u in forest for u in NB4[q]))
    available=sum(c[p] for p,b in own if b<25)
    nearby=sum(max(c[q] for q in NB4[h]) for h in homes)
    return [safe/250,stuck/250,clear/500,slack/5,short/250,turns/180,
            unclaimed/160,harvest/400,clash/160,live/350,available/100,nearby/120]

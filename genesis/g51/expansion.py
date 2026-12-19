"""Shortage-aware opening plans and safe choices for the first planting sites."""


def _expand(board,belief,scores,t):
    q,k,c,home,cash,tree=board
    carbon,conf,_=belief
    d,hd,w,cols,nt,price=indicators(board,t)
    for i in range(len(q)):
        bank=cash[i,0]
        planters=w[i,0]-cols[i,0]
        opening=t<50
        # Compare the harvest with the amount that unlocks the next purchase.
        goal=30 if planters==0 else min(50,price[i])
        if cols[i,0]<2:
            goal=30
        enemy=q[i,1,k[i,1]==1]
        reach=DIST[enemy].min(0) if len(enemy) else np.full(225,20)
        fertile=carbon[0]/(1.+.56*(tree[i,STEP[:,1:]]!=0).sum(1))
        yield_map=fertile[STEP[:,1:]].sum(1)*(1.-.9625**min(45,299-t))
        target=(tree[i]==0)&(reach>=2)&(d[i,0]>0)&(d[i,1]>0)
        unseen=(1-conf[0])[STEP[:,1:]].sum(1)
        bonus=(yield_map-price[i]+7*unseen)*target
        # A new planter near a cluster of viable sites is much more useful
        # than a second recruit at a depot already covered by a planter.
        if cols[i,0]>=2 and t<240:
            for j,base in enumerate(home[i,0]):
                nearby=(DIST[base]<=3)&(DIST[base]>0)
                present=((k[i,0]==2)&(DIST[base,q[i,0]]<4)).sum()
                scores[i,10+j,2]+=np.clip(bonus[nearby].max()/45,0,1.6)-1.7*present
                if opening and planters==1 and not present:
                    scores[i,10+j,2]+=2.
                if planters>=3 or (planters>=2 and not opening and cols[i,0]<7):
                    scores[i,10+j,2]-=5.
                if reach[base]<2:
                    scores[i,10+j,2]-=16.
        for j in np.flatnonzero(k[i,0]):
            pos=q[i,0,j]
            dst=STEP[pos]
            load=c[i,0,j]
            logits=scores[i,j]
            if k[i,0,j]==1:
                if opening and load>0:
                    extra=.30*carbon[0,pos]
                    useful=(bank<goal<=bank+load) or load>38
                    if useful and (extra<max(5.,load/(hd[i,0,j]+2)) or load>=45):
                        logits+=2.8*(hd[i,0,j]-d[i,0,dst])
                        logits[0]-=2.
                    if extra>=6 and load<18 and reach[pos]>=2 and bank+load<goal:
                        logits[0]+=2.4
                continue
            if reach[pos]>=2 and target[pos] and bank>=price[i]:
                # At our planter, the four inputs to yield_map are visible.
                net=yield_map[pos]-price[i]
                if net>12 and opening:
                    logits[0]+=3.
                if net<0:
                    logits[0]-=6.
            if t<100:
                best=np.flatnonzero(bonus>10)
                if len(best):
                    distance=DIST[dst[:,None],best]
                    score=np.maximum(0,bonus[best])[None,:]/(1+distance)**1.5
                    access=score.max(1)
                    logits+=np.clip((access-access[0])/12.,-2.,2.)
            # Avoid walking within a move of a hunter to chase a distant tree.
            logits-=(reach[dst]<2)*12.
            logits-=(reach[dst]==2)*1.4

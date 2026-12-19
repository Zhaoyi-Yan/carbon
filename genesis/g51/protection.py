"""Allocation of a small number of collectors to contested young trees."""


def _protect(board,belief,scores,t):
    if t>=283:
        return
    carbon=belief[0][0]
    q,k,c,homes,bank,trees=board
    d,hd,w,cols,nt,price=indicators(board,t)
    left=299-t
    for i in range(len(q)):
        row=scores[i]
        own=q[i,0]
        collectors=np.flatnonzero(k[i,0]==1)
        gardeners=np.flatnonzero(k[i,0]==2)
        enemies=q[i,1,k[i,1]==1]
        thieves=q[i,1,k[i,1]==2]
        def nearest(points):
            return DIST[points].min(0) if len(points) else np.full(225,16)
        danger=nearest(enemies)
        guard=nearest(own[collectors])
        theft=nearest(thieves)
        life=np.minimum(50-abs(trees[i]),left)
        sites=STEP[:,1:]
        overlap=(trees[i,sites]!=0).sum(1)
        reserves=(carbon/(1.+.55*overlap))[sites].sum(1)
        yield_left=reserves*(1.-.9625**np.maximum(life,0))
        # Score the race to intercept the thief and keep a route for delivery.
        protected=set()
        defenders=set()
        threats=[]
        for cell in np.flatnonzero((trees[i]>0)&(life>6)&(theft<=6)):
            for invader in thieves:
                dist=DIST[cell,invader]
                if dist>6 or dist>=life[cell]:
                    continue
                for j in collectors:
                    here=own[j]
                    reach=DIST[here,cell]
                    if reach>dist+2 or c[i,0,j]>16:
                        continue
                    worth=(yield_left[cell]+22)/(dist+1)-.75*reach-.25*c[i,0,j]
                    if worth>4:
                        threats.append((worth,int(j),int(cell),int(invader)))
        for worth,j,cell,invader in sorted(threats,reverse=True):
            if len(defenders)>=min(3,len(collectors)//2):
                break
            if j in defenders or invader in protected:
                continue
            dst=STEP[own[j]]
            # Intercept at the closest point on a shortest path to the tree.
            route=DIST[cell]+DIST[invader]==DIST[cell,invader]
            meet=np.flatnonzero(route&(DIST[own[j]]<=DIST[invader]+1))
            target=meet[np.argmin(DIST[invader,meet]+.4*DIST[own[j],meet])] if len(meet) else cell
            cost=2.*DIST[dst,target]+.8*DIST[dst,invader]+.5*DIST[dst,cell]
            penalty=(danger[dst]<=1)*(dst!=invader)*2.
            row[j]+=np.clip((cost[0]-cost)*3.2,-10.,10.)-penalty
            row[j]+=(dst==invader)*5.
            defenders.add(j)
            protected.add(invader)
        # Keep an early base of collectors even if the first trees are stolen.
        if t<245 and len(collectors)<4 and len(gardeners)>0:
            row[10:,1]+=4.5
            row[10:,2]-=6.
        if t<240 and len(gardeners)>=2 and len(collectors)<7:
            row[10:,2]-=7.
        # Route planters to different affordable captures. Judge opportunity
        # by remaining carbon and enemy cover instead of just tree age.
        targets=np.flatnonzero((trees[i]<0)&(life>5)&(danger>=2))
        used=set()
        for j in sorted(gardeners,key=lambda j:DIST[own[j],targets].min() if len(targets) else 99):
            pos=own[j]
            dst=STEP[pos]
            if trees[i,pos]==0 and bank[i,0]>=price[i]:
                defend=guard[pos]<=theft[pos]+1
                hold=min(35,left) if defend else min(10,max(2,theft[pos]+2))
                profit=reserves[pos]*(1.-.9625**hold)-price[i]
                if profit<3 or (guard[pos]>4 and theft[pos]<5):
                    row[j,0]-=14.
                elif t<50 and guard[pos]>3:
                    row[j,0]-=3.
            if bank[i,0]<20 or not len(targets):
                continue
            allowed=[p for p in targets if p not in used and DIST[pos,p]<min(8,life[p]-2)]
            if not allowed:
                continue
            def value(p):
                return (yield_left[p]+25.)*min(1.,(danger[p]-1)/2.)/(1.+DIST[pos,p])
            goal=max(allowed,key=value)
            if value(goal)<6.:
                continue
            used.add(goal)
            if pos==goal:
                row[j,0]+=12.
            else:
                row[j]+=4.5*(DIST[pos,goal]-DIST[dst,goal])
                row[j]-=(danger[dst]<=1)*10.
                if DIST[pos,goal]<3 and bank[i,0]<50 and len(collectors)>=3:
                    row[10:,1:3]-=5.

"""Fixed estimates of arrivals. This module receives only the last three public player frames."""
from functools import lru_cache

H=(3,5,10)
TACTICS=('zero','distance','intent','route')
def dist(x,y):
    i,j=abs(x//15-y//15),abs(x%15-y%15)
    return min(i,15-i)+min(j,15-j)
D=[[dist(x,y) for y in range(225)] for x in range(225)]
ADJ=[[y for y,d in enumerate(row) if d==1] for row in D]
BOX=[[y for y in range(225) if D[x][y]<=2 and
      min(abs(x//15-y//15),15-abs(x//15-y//15))<=1 and
      min(abs(x%15-y%15),15-abs(x%15-y%15))<=1] for x in range(225)]

def centers(players):
    return [b for p in players for b in sorted(p[1].values())]

def fleet(p):
    return {u:(q,c) for u,(q,c,k) in p[2].items() if k=='COLLECTOR'}

def routes(x,c,b,rivals,trees):
    """Best discounted shortest path. A base credits arrivals even in a collision."""
    distance=D[x][b]
    intercept=[q for q,v in rivals.values() if v<=c]
    @lru_cache(None)
    def score(y):
        left=D[y][b]
        if left==0:
            return 1.
        turn=distance-left
        cont=max(score(z) for z in ADJ[y] if D[z][b]==left-1)
        if turn==0:
            return cont
        # Only the next square admits a reliable reachability test. Discount more remote threats.
        if turn==1 and any(D[y][q]<=1 for q in intercept):
            cont*=.34
        elif turn<=3 and any(D[y][q]<=1 for q in intercept):
            cont*=.74
        elif turn>3 and any(D[y][q]<=1 for q in intercept):
            cont*=.90
        return cont*max(0.,1-.1*sum(trees.get(q,0)>=turn for q in BOX[y]))
    return score(x)

def predict(history):
    assert len(history)==3
    now=history[-1]
    bases=centers(now)
    assert len(set(bases))==4
    out={a:{h:[0.]*4 for h in H} for a in TACTICS}
    press=[any(c<=10 and D[q][b]<=1 for q,c in fleet(now[1-j//2]).values())
           for j,b in enumerate(bases)]
    for i,p in enumerate(now):
        rivals=fleet(now[1-i])
        trees={q:50-age for q,age in now[1-i][3].values()}
        for u,(x,c) in fleet(p).items():
            if c<=0:
                continue
            prev=history[1][i][2].get(u,(x,))[0]
            prev2=history[0][i][2].get(u,(prev,))[0]
            opts=[]
            for j in (2*i,2*i+1):
                b=bases[j]
                d=D[x][b]
                if d>max(H):
                    continue
                assert d>0
                trend=(D[prev][b]-d)*.7+(D[prev2][b]-D[prev][b])*.3
                # No fitted parameters. A recent approach matters most for a tight deadline.
                ready=min(.98,max(.08,.34+.34*trend+.24*min(1,c/100)+.11*(d<=2)))
                opts.append((d,j,ready,routes(x,c,b,rivals,trees)))
            if not opts:
                continue
            d,j,*_=min(opts)
            for h in H:
                if d>h:
                    continue
                out['distance'][h][j]+=c
                for name in ('intent','route'):
                    choices=[]
                    for r,k,p0,safety in opts:
                        if r>h:
                            continue
                        chance=1-(1-p0)*(.86**(h-r))
                        if name=='route':
                            chance*=safety+(1-safety)*min(.52,.09*(h-r))
                        choices.append((chance*(.87**(r-d)), -r, -k, chance))
                    _,_,neg,chance=max(choices)
                    out[name][h][-neg]+=c*chance
    return out,press

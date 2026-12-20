"""G8. Score every contested landing square before either side acts."""
import math
import numpy as np


def _g8_odds(p):
    return math.log((p+.0001)/(1.0001-p))


def _g8_cases(players,s,t,raw,gru,step,dist):
    _,home,ours,_=players[s]
    _,base,theirs,_=players[1-s]
    for w,(p,b,k) in ours.items():
        if k!='COLLECTOR' or b<70:
            continue
        near=[(u,r,c) for u,(r,c,j) in theirs.items() if j=='COLLECTOR' and c<=b and dist[p][r]<=2]
        if not near:
            continue
        d=min(dist[p][v] for v in home.values())
        for a,q in enumerate(step[p]):
            if q in base.values():
                continue
            paths=[]
            for u,r,c in near:
                if dist[r][q]>1:
                    continue
                j=next(i for i,v in enumerate(step[r]) if v==q)
                paths.append((u,j,float(raw[u][j]),float(gru[u][j]),r,c))
            if not paths:
                continue
            rawp=1-math.prod(1-x[2] for x in paths)
            grup=1-math.prod(1-x[3] for x in paths)
            u,j,y,z,r,c=max(paths,key=lambda x:x[2]+x[3])
            left=299-t
            dq=min(dist[q][v] for v in home.values())
            db=min(dist[r][v] for v in base.values())
            guards=[load for v,load,role in ours.values()
                    if role=='COLLECTOR' and dist[v][q]<=1 and v!=p]
            f=[_g8_odds(rawp)/5,_g8_odds(grup)/5,rawp,grup,abs(rawp-grup),
               min(b,450)/180,min(c,250)/100,c==0,d/7,d-dq,q==p,q==r,
               db/7,db-min(dist[q][v] for v in base.values()),dist[p][r]-1,
               min(guards,default=1000)<=c,len(guards)/3,len(paths)-1,len(near)/4,
               sum(v==q for v,l,h in theirs.values()),sum(v==q for v,l,h in ours.values()),
               min(1,(left-d)/7),left<=d+2,left<50,t/299,max(raw[u]),max(gru[u])]
            yield w,a,int(q),b,paths,f


def _g8_prob(x,params):
    w,b,v,c,u,d=params
    z=np.tanh(x@w.T+b)
    z=np.tanh(z@v.T+c)
    logit=(z@u.T+d)[:,0]+2.5*(x[:,0]+x[:,1])
    return 1/(1+np.exp(-np.clip(logit,-25,25)))

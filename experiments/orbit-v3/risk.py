import numpy as np

# All features use the public board shared by the two players, without map carbon.
_HOME_ROUTES = {}


def _routes(bases):
    key = tuple(sorted(bases))
    if key not in _HOME_ROUTES:
        dist = [min(row[b] for b in key) for row in RING_DIST]
        advance = [[v for v in NB4[p] if dist[v] < d] for p,d in enumerate(dist)]
        _HOME_ROUTES[key] = dist, advance
    return _HOME_ROUTES[key]


def _transport_rows(players, left):
    carriers, rows = [], []
    for side in (0,1):
        team, opp = players[side], players[1-side]
        dist, advance = _routes(team[1].values())
        hostiles = set(t[0] for t in opp[3].values())
        rivals = [(p,c) for p,c,k in opp[2].values() if k=='COLLECTOR']
        escorts = [p for p,c,k in team[2].values() if k=='COLLECTOR' and not c]
        for wid,(p,c,k) in team[2].items():
            if k!='COLLECTOR' or c<20:
                continue
            d = dist[p]
            targets = advance[p]
            enemies = [q for q,cg in rivals if cg<=c]
            near = [RING_DIST[p][q] for q in enemies]
            guards = [RING_DIST[p][q] for q in escorts]
            # For each first step, inspect the following step as well. An
            # adversary reaching the same square on the same tick can capture.
            immediate = [q for q in enemies if RING_DIST[p][q]<=4]
            safe, clear, shielded, avenues = 0,0,0,0
            for v in targets:
                dv = RING_DIST[v]
                ok = all(dv[q]>1 for q in immediate) or not dist[v]
                safe += ok
                shielded += any(dv[q]<=1 for q in escorts)
                clear += v not in hostiles
                if ok:
                    avenues += sum(not dist[u] or all(RING_DIST[u][q]>2 for q in immediate)
                                   for u in advance[v])
            free = sum(all(RING_DIST[v][q]>1 for q in immediate) for v in NB4[p])
            lane = sum(dist[q]<d and RING_DIST[p][q]+dist[q]<=d+1 for q in enemies)
            allied = sum(any(RING_DIST[v][q]<=1 for q in immediate) for v in escorts)
            covered = sum(q in hostiles for q in (p,)+tuple(NB8[p]))
            rows.append([min(left/60.,1.),min(left/20.,1.),d>left,d==left,
                         d/8.,min(3.,c/200.),c<100,c>=300, len(targets)/2.,safe/2.,
                         safe==0,free/4.,avenues/4.,clear/2.,shielded/2.,lane/3.,
                         min(near,default=14)/7.,sum(x==1 for x in near),
                         sum(x<=2 for x in near)/2.,sum(x<=3 for x in near)/3.,
                         min(guards,default=14)/7.,sum(x<=2 for x in guards)/2.,
                         allied/3.,covered/2.,len(escorts)/6.,len(rivals)/8.,
                         sum(x==0 for _,x in rivals)/6.,len(hostiles)/6.,
                         min(team[0]/100.,1.),min(opp[0]/100.,1.),
                         min((RING_DIST[p][q] for q in hostiles),default=14)/7.,
                         sum(d==RING_DIST[p][q] for q in team[1].values())==2])
            carriers.append((side,wid,p,c))
    return carriers,rows


def _predict_transport(features, params):
    x=np.asarray(features,dtype=np.float32)
    a,b,c,d,e,f=params
    h=x @ a.T+b
    h=h/(1+np.exp(-np.clip(h,-30.,30.)))
    h=h @ c.T+d
    h=h/(1+np.exp(-np.clip(h,-30.,30.)))
    return 1./(1.+np.exp(-np.clip(h @ e.T+f,-30.,30.)))

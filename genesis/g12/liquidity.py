# Opening only. Estimate how long empty staff slots remain unfunded in the
# next four turns. Value a small deposit if it changes the next hire date.
def _capital12(board,s):
    if board.step>=100:return 0.
    workers=board.workers[s]
    n=len(workers)
    if n>=10:return 0.
    homes=tuple(board.bases[s].values())
    demand=min(4,10-n)
    cash=board.cash[s]
    flow=[0.]*5
    for p,c,k in workers.values():
        if k!='COLLECTOR' or c<=0:continue
        t=min(RING_DIST[p][q] for q in homes)
        if 0<t<=4:
            pressure=any(j=='COLLECTOR' and y<=c and RING_DIST[p][q]<=2
                         for q,y,j in board.workers[1-s].values())
            flow[t]+=c*(.48 if pressure else .95)
    # Credit only existing local stock, declining with the remaining lifetime.
    for p,age in board.trees[s].values():
        income=.025*sum(board.carbon[q] for q in NB4[p])
        for t in range(1,min(5,51-age)):
            flow[t]+=income
    idle=0.
    for t in range(4):
        cash+=flow[t]
        if cash>=30 and demand:
            demand-=1
            cash-=30
        idle+=demand
    return -min(1.,(100-board.step)/40.)*(idle*2.8+2.5*(10-n))


def _expand12(states,side):
    return np.array([_capital12(b,side)-_capital12(b,1-side) for b in states])

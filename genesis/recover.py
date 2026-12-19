"""Recover production when no collector is left, if a safe base is available."""
if 'History' not in globals():
    from policy import MOVES, DST, DIST


def recover(view,cfg,actions):
    side=view['player']
    team=view['players'][side]
    cash,bases,workers,_=team
    if (cash<cfg['recCollectorCost'] or len(workers)>=cfg['workerLimit']
            or cfg['episodeSteps']-1-view['step']<=6
            or any(kind=='COLLECTOR' for _,_,kind in workers.values())):
        return actions
    reserved={int(DST[q,MOVES.index(actions.get(uid,''))]) for uid,(q,_,_) in workers.items()}
    attackers=[q for q,c,kind in view['players'][1-side][2].values() if kind=='COLLECTOR' and c==0]
    # A newly recruited empty collector can tie against any enemy empty
    # collector that can reach its base. Preserve the last hire in that case.
    choices=[]
    for uid,cell in bases.items():
        clearance=min((int(DIST[cell,q]) for q in attackers),default=15)
        if cell not in reserved and clearance>=2:
            if actions.get(uid)=='RECCOLLECTOR':
                # Check affordability in base order in case an earlier planter
                # would consume the last recruitment budget.
                before=list(bases)[:list(bases).index(uid)]
                if cash>=cfg['recCollectorCost']+sum(cfg['recPlanterCost'] for b in before
                                                      if actions.get(b)=='RECPLANTER'):
                    return actions
            choices.append((clearance,uid))
    if not choices:
        return actions
    fixed={k:v for k,v in actions.items() if k not in bases}
    fixed[max(choices)[1]]='RECCOLLECTOR'
    return fixed

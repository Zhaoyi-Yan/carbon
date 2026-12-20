# Evaluate only changed offensive assignments. Both actions face the same
# forecasts. Charge for lost home deliveries as well as gains from denial.
_G13_ROLL=None
_G4_TRACE.update(checked=0,vetoed=0)


def _worth13(b,s,ref,raid,pred):
    if _G13_ROLL is None:return False
    start,known,cfg,opp,emv,erc=_G13_ROLL
    if _CLOCK()-start>.72:return False
    greedy=decode_actions(opp,emv,erc,cfg)
    replies=[pred] if greedy==pred else [pred,greedy]
    n=len(replies)
    states=[_step(b,s,x,y,cfg) for x in (ref,raid) for y in replies]
    initial=np.array([_economic(x,s,cfg) for x in states])
    for _ in range(3):
        if _CLOCK()-start>.775:return False
        states=_roll(states,known,cfg)
    # Use an identical evaluation on both arms even close to the time limit.
    last=np.array([_economic(x,s,cfg) for x in states])
    funds=np.array([x.cash[s]-x.cash[1-s] for x in states])
    total=.18*initial+.67*last+.15*funds
    gain=total[n:]-total[:n]
    _G4_TRACE['checked']+=1
    return .75*float(gain.mean())+.25*float(gain.min())>3.

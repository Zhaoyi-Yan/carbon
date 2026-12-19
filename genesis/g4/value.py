"""Differential value on a masked or hypothetical board. Shared by training and play."""

def _g4_features(states,side,cfg,network):
    pair=[_asset_pair(b,cfg) for b in states]
    frozen=_forecast(pair,_V2_PARAMS)
    left=cfg.get('episodeSteps',300)-1-states[0].step
    sign=1-2*side
    cash=np.array([s.cash[side]-s.cash[1-side] for s in states])
    economic=np.array([_economic(b,side,cfg) for b in states])
    v2=cash+sign*_project(frozen,sign*(economic-cash),left,1.)
    # V2 decomposes tree value, transport and employment. Keep terms in
    # approximate cash units so the regression penalty has a stable meaning.
    assets=np.asarray(pair)
    a=assets[:,side]-assets[:,1-side]
    age_gate=min(1.,max(0.,left/30))
    early_gate=min(1.,max(0.,left/70))
    base=cash+.5*(v2-cash)+.5*(economic-cash)
    nn=(network[side::2]-network[1-side::2])*.5
    x=np.column_stack([
        economic-base,v2-base,
        nn[:,0]*160,nn[:,1]*300,nn[:,2]*380,
        a[:,16]*500,a[:,18]*350,a[:,21]*300,a[:,22]*250,
        (a[:,9]*8*40+a[:,10]*3*35)*early_gate,
        a[:,11]*6*45*age_gate,a[:,6]*30*early_gate,
        a[:,29]*700*age_gate,a[:,31]*400*age_gate,
        a[:,32]*240*age_gate,a[:,33]*240*age_gate])
    return cash,base,x


def _g4_score(states,side,cfg,network,coeff):
    left=cfg.get('episodeSteps',300)-1-states[0].step
    if left<=0:
        return np.array([b.cash[side]-b.cash[1-side] for b in states])
    cash,base,x=_g4_features(states,side,cfg,network)
    # Centre within each common reply in the caller. Clip only the fitted
    # correction so the account balance remains exact at the horizon.
    adjust=np.clip(x@coeff,-160.,160.)
    return base+adjust*min(1.,max(0.,(left-2)/10))

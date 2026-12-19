import numpy as np

# Training and packaged inference share this implementation. Rows are always
# seat 0 then seat 1. Swapping the two rows negates all value outputs.
def _forecast(features, params):
    x = np.asarray(features,dtype=np.float32)
    diff = x - x[:,::-1,:]
    data = np.concatenate((x, diff),axis=-1)
    out = 0.
    for a,b,c,d,e,f in params:
        h = data @ a.T + b
        h = h / (1. + np.exp(-np.clip(h,-50.,50.)))
        h = h @ c.T + d
        h = h / (1. + np.exp(-np.clip(h,-50.,50.)))
        h = h @ e.T + f
        out = out + h[:,0] - h[:,1]
    return out / len(params)


def _project(raw, prior, remaining, alpha):
    # Train in cash units relative to the current account difference. Keep
    # long-horizon predictions from dominating when simulation reaches the end.
    delta = .15*raw[:,0]*260. + .55*raw[:,1]*450. + .30*raw[:,2]*650.
    gate = np.clip((remaining-3.)/14.,0.,1.)
    return prior + alpha * gate * np.clip(delta-prior,-480.,480.)


def _state_values(boards, side, cfg, start):
    prior = [_economic(s,side,cfg) for s in boards]
    left = cfg.get('episodeSteps',300) - 1 - boards[0].step
    if left <= 3 or _CLOCK() - start > .48:
        return prior
    raw = _forecast([_asset_pair(s,cfg) for s in boards], _V2_PARAMS)
    sign = 1 if side == 0 else -1
    cash = np.array([s.cash[0]-s.cash[1] for s in boards])
    residual = _project(raw,sign*np.asarray(prior)-cash,left,_V2_ALPHA)
    return (sign*(cash+residual)).tolist()

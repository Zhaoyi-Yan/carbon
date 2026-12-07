"""A planter movement policy learned from Athena's public moves, applied under a tree deficit."""
import numpy as np

_GR_ACTIONS = ('NONE','UP','RIGHT','DOWN','LEFT')
_gr_row, _gr_col = np.divmod(np.arange(225),15)
_GR_LAND = np.stack([((_gr_row+r)%15)*15+(_gr_col+c)%15
                     for r,c in ((0,0),(-1,0),(0,1),(1,0),(0,-1))],axis=1)
_gr_dr = abs(_gr_row[:,None] - _gr_row)
_gr_dc = abs(_gr_col[:,None] - _gr_col)
_GR_D = np.minimum(_gr_dr,15-_gr_dr)+np.minimum(_gr_dc,15-_gr_dc)


def _gr_features(players, side, step, visible_carbon, previous):
    own, opp = players[side], players[1-side]
    units = [(key,v[0]) for key,v in own[2].items() if v[2]=='PLANTER']
    if not units:
        return [],None
    keys, cells = zip(*units)
    origin = np.asarray(cells)
    dest = _GR_LAND[origin]
    dist = _GR_D[dest]
    columns = []
    def add(values):
        columns.append(np.broadcast_to(values,dest.shape))

    def positions(coords, weights=None, exclude_self=False):
        if len(coords):
            ds = dist[:,:,coords]
            if exclude_self:
                ds = np.where(np.asarray(coords)[None,None,:]==origin[:,None,None], 15, ds)
            near = ds.min(2)
            force = np.sum((.66 ** ds) * (np.asarray(weights) if weights is not None else 1),axis=2)
        else:
            near = np.full(dest.shape,15)
            force = np.zeros(dest.shape)
        add(near==0)
        add(near==1)
        add(near==2)
        add(np.minimum(near,8)/8)
        add(np.minimum(force,5)/3)
    add(np.arange(5)==0)
    add(step/299)
    add(np.clip(own[0],0,250)/250)
    add(min(1,len(own[3])/10))
    add(min(1,len(opp[3])/10))
    add((len(own[2])-len(opp[2]))/10)
    carb = np.asarray(visible_carbon, dtype=np.float32) / 100
    add(carb[dest])
    add(carb[_GR_LAND[dest][:,:,1:]].sum(2))
    for team in (own,opp):
        positions(list(team[1].values()))
        trees = list(team[3].values())
        positions([v[0] for v in trees],[max(0,1-v[1]/50) for v in trees])
        positions([v[0] for v in trees if v[1]<37])
        workers=list(team[2].values())
        positions([v[0] for v in workers if v[2]=='COLLECTOR'])
        positions([v[0] for v in workers if v[2]=='PLANTER'],exclude_self=team is own)
        positions([v[0] for v in workers if v[2]=='COLLECTOR' and v[1]>=60])
    prior = previous[side][2] if previous else {}
    prev = np.array([prior.get(k,[c])[0] for k,c in units])
    add(prev[:,None]==dest)
    add(_GR_D[prev[:,None],dest]==2)
    add((origin==prev)[:,None])
    return keys,np.stack(columns,axis=-1).astype(np.float32)


def _gr_play(obs, previous, action):
    side, step = obs['player'],obs['step']
    players = obs['players']
    own,opp = players[side],players[1-side]
    if not 20<=step<=273 or len(own[3])>len(opp[3])+1 or own[0]<20:
        return action
    keys,X = _gr_features(players,side,step,obs['carbon'],previous)
    if not keys:
        return action
    logits = (np.maximum(X@_GR_W1+_GR_B1,0)@_GR_W2+_GR_B2).squeeze(-1)
    planned = {k:int(_GR_LAND[v[0],_GR_ACTIONS.index(action.get(k,'NONE'))])
               for k,v in own[2].items()}
    counts = np.bincount(list(planned.values()) + [p for k,p in own[1].items() if k in action],
                         minlength=225)
    hostile = [v[0] for v in opp[2].values() if v[2]=='COLLECTOR']
    young_foe = {v[0] for v in opp[3].values() if v[1]<42}
    for i,k in enumerate(keys):
        old = _GR_ACTIONS.index(action.get(k,'NONE'))
        if counts[planned[k]]>1 or (old==0 and planned[k] in young_foe):
            continue
        dest = _GR_LAND[own[2][k][0]]
        values = logits[i].copy()
        values[(counts[dest]>0)&(dest!=planned[k])] = -100
        if hostile:
            distance = _GR_D[dest][:,hostile].min(1)
            values[(distance<=1) & (distance<distance[old])] = -100
        best = int(values.argmax())
        if best == old or values[best]-values[old] < 1.10:
            continue
        prob = np.exp(values-values[best])
        if 1/prob.sum() < .52:
            continue
        counts[planned[k]]-=1
        counts[dest[best]]+=1
        if best:
            action[k]=_GR_ACTIONS[best]
        else:
            action.pop(k,None)
    return action

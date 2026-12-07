"""Select one low-load hunter for an intercept or a threatened tree, up to two turns out."""
def _ct_pursuit(obs, previous, act, root):
    original = dict(act)
    act = _ct_tactics(obs, previous, act, root)
    side, players, t = obs['player'], obs['players'], obs['step']
    own, opp = players[side], players[1-side]
    if not 12 <= t < 286 or not opp[2]:
        return act
    landings = {k:int(_CT_STEP[v[0],_CT_ACTIONS.index(act.get(k,'NONE'))])
                for k,v in own[2].items()}
    counts = np.bincount(list(landings.values())+[p for k,p in own[1].items() if k in act],minlength=225)
    homes = list(opp[1].values())
    candidates = [(k,p,cargo) for k,(p,cargo,role) in own[2].items() if role=='COLLECTOR'
                  and cargo<=32 and counts[landings[k]]==1 and original.get(k)==act.get(k)]
    valuable = [(key,v) for key,v in opp[2].items() if v[2]=='PLANTER' or v[1]>=75]
    if not candidates or not valuable:
        return act
    worth = [v[0] for _,v in valuable]
    candidates = [unit for unit in candidates if _CT_DIST[unit[1],worth].min()<=4]
    if not candidates:
        return act
    enemy_keys, features = _ct_rows(players, 1-side, t, previous)
    predictions = {}
    if enemy_keys:
        logits = (np.maximum(features@_CT_W1+_CT_B1,0)@_CT_W2+_CT_B2).squeeze(-1)
        probs = np.exp(logits-logits.max(1,keepdims=True))
        predictions = dict(zip(enemy_keys,.94 * probs / probs.sum(1,keepdims=True) + .012))
    own_trees = {v[0]:v[1] for v in own[3].values()}
    distance_home = _CT_DIST[:,homes].min(1)
    first_value, next_value = np.zeros(225), np.zeros(225)
    danger = np.zeros(225)
    for key,(p,cargo,role) in opp[2].items():
        first = _CT_STEP[p]
        second = _CT_STEP[first]
        if role=='COLLECTOR':
            probs = predictions[key]
            if cargo<=32:
                np.add.at(danger,first,probs)
                continue
            if cargo<75:
                continue
            value = min(cargo,450) * 1.20 + 25
            # A carrier that has already banked cannot be intercepted for that cargo.
            value1 = np.where(distance_home[first]>0,value,0)
            value2 = np.where((distance_home[first,None]>0)&(distance_home[second]>0), value,0)
            next_logits = (distance_home[first,None]-distance_home[second])*.95
            next_logits += .50*np.eye(5) - .25*(np.arange(5)==0)
        else:
            young = [loc for loc,age in own_trees.items() if age<40]
            near = _CT_DIST[:,young].min(1) if young else np.full(225,15)
            # Staying on an opposing tree is a legal capture. If it survives this
            # turn it belongs to that planter, so discount a follow-on interception.
            value = 48 + 42*(near[p]<=2) + 35*(p in own_trees and own_trees[p]<39)
            planter_logits = (near[p]-near[first])*.55
            planter_logits[0] += 1.65 if p in own_trees else .25
            probs = np.exp(planter_logits-planter_logits.max())
            probs /= probs.sum()
            next_logits = (near[first,None]-near[second])*.55
            next_logits[:,0] += np.where(near[first]==0,1.65,.25)
            value1, value2 = value, value*.85
        p2 = np.exp(next_logits - next_logits.max(1,keepdims=True))
        p2 /= p2.sum(1,keepdims=True)
        np.add.at(first_value,first,probs*value1)
        np.add.at(next_value,second.ravel(),(probs[:,None]*p2*value2).ravel())
    best_change = None
    for k,p,cargo in candidates:
        old = _CT_ACTIONS.index(act.get(k,'NONE'))
        cells = _CT_STEP[p]
        future = _CT_STEP[cells]
        continuation = next_value[future] - np.minimum(danger[future],1)*20
        continuation[np.isin(future,homes)] = -100
        score = first_value[cells] + .65*continuation.max(1) - (70+cargo)*np.minimum(1,danger[cells])
        score -= np.clip(root[p,old]-root[p],0,5)*3
        if old==0:
            score[old] += float(obs['carbon'][p])*.26
        score[(counts[cells]>0)&(cells!=landings[k])] = -1e6
        score[np.isin(cells,homes)] = -1e6
        best = int(score.argmax())
        gain = score[best]-score[old]
        if best!=old and score[best]>23 and gain>19 and (best_change is None or gain>best_change[0]):
            best_change=(gain,k,best)
    if best_change is not None:
        _,k,best = best_change
        if best:
            act[k]=_CT_ACTIONS[best]
        else:
            act.pop(k,None)
    return act

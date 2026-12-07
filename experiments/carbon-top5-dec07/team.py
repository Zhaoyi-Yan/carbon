"""Blend a transferred team policy into the actual actions considered at the search root."""
def _team_root(obs,x,old_workers,old_bases):
    new_workers,new_bases=_TEAM.forward(x,0)
    own=obs['players'][obs['player']]
    fleet=list(own[2].values())
    def combine(original,advice,positions,weight):
        if not len(positions):return original
        p=np.asarray(positions)
        a=advice[p]
        a=a-a.mean(1,keepdims=True)
        base=original[p]
        centered=base-base.mean(1,keepdims=True)
        scale=np.clip(centered.std(1,keepdims=True),.8,2.4)
        aligned=a*(scale/np.maximum(.65,a.std(1,keepdims=True)))
        alpha=np.asarray(weight).reshape(-1,1)*np.clip(a.std(1,keepdims=True),.45,1.)
        result=original.copy()
        result[p]=base+alpha*(aligned-centered)
        return result
    trust=[]
    for _,cargo,role in fleet:
        w=.58 if role=='COLLECTOR' and cargo<35 else (.36 if role=='PLANTER' else .32)
        if obs['step']>251 and cargo>=60:w*=.42
        trust.append(w)
    workers=combine(old_workers,new_workers,[w[0] for w in fleet],trust)
    bases=combine(old_bases,new_bases,list(own[1].values()),[.42 if len(fleet)<8 else .26])
    return workers,bases

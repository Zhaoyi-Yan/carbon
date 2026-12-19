"""Zero-sum training rewards. Full carbon is used for scoring only."""
from core import np, STEP, indicators


def assets(b,carbon,t):
    q,k,c,homes,cash,tree=b
    left=299-t
    d,hd,w,cols,nt,price=indicators(b,t)
    fleet=np.minimum(4,cols)*42+np.maximum(0,cols-4)*29+np.minimum(w-cols,3)*34
    wealth=.84*(c*(hd<=left)*(.965**hd)).sum(2)+fleet*min(1.,left/30)
    i,p=np.nonzero((tree!=0)&(abs(tree)<50))
    loc=STEP[p,1:]
    overlap=np.zeros_like(tree)
    np.add.at(overlap,(i[:,None],loc),1)
    competitors=overlap[i[:,None],loc]
    # Conservative salvage: at most the next 24 receipts, with overlap.
    life=np.minimum(min(24,left),50-abs(tree[i,p]))
    income=carbon[i[:,None],loc]*(1-(1-.0375*competitors)**life[:,None])/competitors
    np.add.at(wealth,(i,(tree[i,p]<0).astype(int)),income.sum(1)*.9)
    return wealth*min(1,left)


def shaped(previous,after,old_assets,new_assets,terminal,winner,opening):
    # At a 50-turn cutoff keep productive assets. At a true terminal use
    # only official cash and outcome. Reward is antisymmetric across seats.
    delta=after-previous-old_assets+.993*new_assets*(~terminal[:,None])
    score=delta[:,0]-delta[:,1]+terminal*winner*400.
    if opening:
        total=after+new_assets
        score+=np.where(terminal,0.,80.*np.tanh((total[:,0]-total[:,1])/180.))
    return score/120.

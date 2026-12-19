"""Batched default-rule simulator for the single-file agent, starting from beliefs."""
if "STEP" not in globals():
    from core import np, STEP, RING
def _decimal(x,places):
    rounded=np.round(x,places)
    scaled=x*(10**places)
    # NumPy rounds via a scaled product. Use Python's rule near ties.
    i=np.flatnonzero((scaled-np.floor(scaled)==.5).ravel())
    if len(i):
        v=x.ravel()[i]
        rounded.flat[i]=[round(float(z),places) for z in v]
    return rounded


def advance(board,estimate,actions):
    """Joint orders reserve all friendly destinations, including recruitment."""
    pos,role,cargo,homes,bank,wood=board
    n=len(pos)
    row=np.arange(n)
    ri=row[:,None]
    both=np.arange(2)
    target=STEP[pos,actions[:,:,:10]].copy()
    kind=role.copy()
    load=cargo.astype(np.float64,copy=True)
    stationary=actions[:,:,:10]==0
    cash=bank.copy()
    c=estimate.astype(np.float64,copy=True)
    forest=wood.copy()
    blocked=np.zeros((n,225),bool)
    expired=np.abs(forest)>=50
    blocked[expired]=True
    c[expired]=30.
    forest[expired]=0
    forest+=np.sign(forest)
    market=20+5*1.235**(forest!=0).sum(1)
    cost=np.where(np.stack(((wood>0).any(1),(wood<0).any(1)),1),market[:,None],20.)
    count=(role>0).sum(2)
    for h in range(2):
        hire=actions[:,:,10+h]
        i,s=np.nonzero((hire!=0)&(cash>=30)&(count<10))
        j=count[i,s]
        target[i,s,j]=homes[i,s,h]
        kind[i,s,j]=hire[i,s]
        stationary[i,s,j]=True
        load[i,s,j]=0
        cash[i,s]-=30
        count[i,s]+=1

    # Each side has at most one worker per cell. A collision therefore has
    # at most two participants, a unique lightest collector wins.
    occ=np.full((n,225),-1,np.int16)
    i,j=np.nonzero(kind[:,1])
    occ[i,target[i,1,j]]=j
    opp=occ[ri,target[:,0]]
    i,j=np.nonzero((kind[:,0]>0)&(opp>=0))
    l=opp[i,j]
    p=target[i,0,j]
    blocked[i,p]=True
    a=np.where(kind[i,0,j]==1,load[i,0,j],np.inf)
    b=np.where(kind[i,1,l]==1,load[i,1,l],np.inf)
    total=load[i,0,j]+load[i,1,l]
    kind[i[a>=b],0,j[a>=b]]=0
    kind[i[b>=a],1,l[b>=a]]=0
    load[i,0,j]=np.where(a<b,total,0)
    load[i,1,l]=np.where(b<a,total,0)
    base=np.zeros_like(forest)
    for s in (0,1):
        base[ri,homes[:,s]]=1-2*s
    owner=np.sign(forest[i,p])+base[i,p]
    tie=(a==b)
    paid=tie&(owner!=0)
    np.add.at(cash,(i[paid],(owner[paid]<0).astype(int)),total[paid])
    drop=tie&(owner==0)
    c[i[drop],p[drop]]=np.minimum(100,c[i[drop],p[drop]]+total[drop])

    here=base[row[:,None,None],target]
    i,s,j=np.nonzero((kind==1)&(here!=0))
    who=(here[i,s,j]<0).astype(int)
    lose=(who!=s)&(load[i,s,j]<=0)
    np.add.at(cash,(i,who),load[i,s,j])
    load[i,s,j]=0
    kind[i[lose],s[lose],j[lose]]=0

    stop=(kind>0)&stationary
    i,s,j=np.nonzero(stop)
    blocked[i,target[i,s,j]]=True
    i,s,j=np.nonzero(stop&(kind==1)&(here==0))
    p=target[i,s,j]
    gathered=.3*c[i,p]*(forest[i,p]==0)
    load[i,s,j]+=gathered
    c[i,p]-=gathered
    # Resolve sequential spending in worker order. Same-turn new trees do
    # not change the price and do not absorb until the following turn.
    waiting=stop&(kind==2)&(here==0)
    for slot in np.flatnonzero(waiting.any(axis=(0,1))):
        i,s=np.nonzero(waiting[:,:,slot])
        p=target[i,s,slot]
        age=forest[i,p]
        sign=1-2*s
        plant=(age==0)&(cash[i,s]>=cost[i,s])
        grab=(sign*age<0)&(cash[i,s]>=20)
        cash[i,s]-=np.where(plant,cost[i,s],np.where(grab,20.,0.))
        forest[i,p]=np.where(plant,sign,np.where(grab,-age,age))
        c[i[plant],p[plant]]=0.

    # Accumulate simultaneous tree receipts before applying reductions.
    i,p=np.nonzero(forest)
    side=(forest[i,p]<0).astype(int)
    mature=np.abs(forest[i,p])>1
    near=STEP[p,1:]
    blocked[i,p]=True
    blocked[i[:,None],near]=True
    protected=(forest!=0)
    h,s,j=np.nonzero(stop&(kind==1))
    protected[h,target[h,s,j]]=True
    mined=c[i[:,None],near]*.0375*~protected[i[:,None],near]*mature[:,None]
    drain=np.zeros_like(c)
    np.add.at(drain,(i[:,None],near),mined)
    c-=drain
    np.add.at(cash,(i,side),mined.sum(1))
    i,s,j=np.nonzero(kind==1)
    neighbor=forest[i[:,None],RING[target[i,s,j]]]
    thieves=(((1-2*s[:,None])*neighbor)<-1).sum(1)
    toll=load[i,s,j]*.1*thieves
    load[i,s,j]-=toll
    np.add.at(cash,(i,1-s),toll)
    c=np.where(blocked,c,np.minimum(c*1.03,100.))
    # Restore packed worker order so later actions can use the same masks.
    dest=np.argsort(kind==0,axis=2,kind='stable')
    q=np.take_along_axis(target,dest,axis=2)
    k=np.take_along_axis(kind,dest,axis=2)
    carried=np.take_along_axis(load,dest,axis=2)
    q[k==0]=0
    carried[k==0]=0
    return (q,k,carried,homes,_decimal(cash,2),forest),_decimal(c,3)

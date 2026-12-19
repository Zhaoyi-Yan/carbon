"""Genesis G5.1. Independent toroidal observation, actor inputs and legal joint sampler."""
import base64
import io
import math
import time
import numpy as np

MOVES=('', 'UP', 'RIGHT', 'DOWN', 'LEFT')
RECRUIT=('', 'RECCOLLECTOR', 'RECPLANTER')
P=np.arange(225)
Y,X=np.divmod(P,15)
STEP=np.stack([P,(Y-1)%15*15+X,Y*15+(X+1)%15,(Y+1)%15*15+X,Y*15+(X-1)%15],1)
DX=np.abs(X[:,None]-X)
DY=np.abs(Y[:,None]-Y)
DIST=(np.minimum(DX,15-DX)+np.minimum(DY,15-DY)).astype(np.int16)
RING=np.array([((Y+dy)%15)*15+(X+dx)%15 for dy in (-1,0,1) for dx in (-1,0,1)]).T
SYMMETRIES=(Y*15+14-X,(14-Y)*15+X,224-P)
FIELD=np.ascontiguousarray(np.exp(-1.25*DIST).astype('f'))
CHOICES=np.arange(5)
SLOTS=np.arange(10)
INF=1.e5
N_FEATURES=52
N_GLOBAL=28


def view_from_observation(obs):
    """One row per acting seat. Neither the map seed nor hidden carbon is an input."""
    side=int(obs['player'])
    q=np.zeros((1,2,10),np.int16)
    kind=np.zeros_like(q)
    load=np.zeros_like(q,dtype='f')
    homes=np.zeros((1,2,2),np.int16)
    cash=np.zeros((1,2),np.float64)
    trees=np.zeros((1,225),np.int16)
    for i in (0,1):
        p=obs['players'][side^i]
        cash[0,i]=p[0]
        homes[0,i]=list(p[1].values())
        for j,(pos,c,role) in enumerate(p[2].values()):
            q[0,i,j]=pos
            load[0,i,j]=c
            kind[0,i,j]=1 if role=='COLLECTOR' else 2
        for pos,age in p[3].values():
            trees[0,pos]=(1-2*i)*age
    return (q,kind,load,homes,cash,trees)


def flip(board):
    q,kind,load,homes,cash,trees=board
    return q[:,::-1],kind[:,::-1],load[:,::-1],homes[:,::-1],cash[:,::-1],-trees


def twin(board):
    return tuple(np.concatenate((a,b)) for a,b in zip(board,flip(board)))


def visible(board):
    q,k,*_=board
    n=len(q)
    vis=np.zeros((n,225),bool)
    i,j=np.nonzero(k[:,0]==1)
    vis[i,q[i,0,j]]=True
    i,j=np.nonzero(k[:,0]==2)
    vis[i[:,None],STEP[q[i,0,j],1:]]=True
    return vis


class Memory:
    def __init__(self,n):
        self.carbon=np.full((n,225),9.6,dtype='f')
        self.conf=np.zeros_like(self.carbon)
        self.trees=np.zeros_like(self.carbon,bool)
        self.previous=np.zeros_like(self.carbon)
        self.cargo=np.full_like(self.carbon,-1.)

    def see(self,b,masked,t):
        q,k,c,homes,_,age=b
        n=len(q)
        a=self.carbon
        trees=age!=0
        if t:
            near=np.zeros_like(age)
            i,p=np.nonzero(trees)
            np.add.at(near,(i[:,None],STEP[p,1:]),1)
            # Unseen initial blanks stay blank. Regeneration saturates conditional
            # on there being carbon; unknown cells do not converge to 100.
            a[:]=np.minimum(100.,a*np.where(near,1.-.0375*near,1.03))
            a[:]=np.minimum(a,44.+56.*self.conf)
            gone=self.trees & ~trees
            a[gone]=30.
            self.conf[gone]=1.
            self.conf*=.999
            i,j=np.nonzero(k[:,1]==1)
            p=q[i,1,j]
            old=self.cargo[i,p]
            gain=c[i,1,j]-old
            inferred=(old>=0)&(gain>.01)&(gain<=30.01)
            a[i[inferred],p[inferred]]=gain[inferred]*7/3
            self.conf[i[inferred],p[inferred]]=.86
        self.cargo.fill(-1)
        i,j=np.nonzero(k[:,1]==1)
        self.cargo[i,q[i,1,j]]=c[i,1,j]
        self.trees=trees
        rows=np.arange(n)[:,None]
        a[rows,homes.reshape(n,4)]=0
        self.conf[rows,homes.reshape(n,4)]=1
        vis=visible(b)
        i,p=np.nonzero(vis)
        vals=masked[i,p]
        for mirror in SYMMETRIES:
            dest=mirror[p]
            fresh=(self.conf[i,dest]==0)&~trees[i,dest]
            a[i[fresh],dest[fresh]]=vals[fresh]
            self.conf[i[fresh],dest[fresh]]=.55
        a[i,p]=vals
        self.conf[i,p]=1.
        a[trees]=0
        self.conf[trees]=1.
        return a,self.conf,self.previous

    def remember(self,b):
        q,k=b[:2]
        self.previous.fill(0)
        i,j=np.nonzero(k[:,0])
        self.previous[i,q[i,0,j]]=1.


def indicators(b,t):
    q,k,c,homes,cash,trees=b
    left=299-t
    d=np.minimum(DIST[homes[:,:,0]],DIST[homes[:,:,1]])
    hd=d[np.arange(len(q))[:,None,None],np.arange(2)[None,:,None],q]
    workers=(k>0).sum(2)
    cols=(k==1).sum(2)
    count=np.stack([(trees>0).sum(1),(trees<0).sum(1)],1)
    cost=20+5*1.235**np.minimum(32,((trees!=0)&(abs(trees)<50)).sum(1))
    cost=np.where(count[:,0]>0,cost,20.)
    return d,hd,workers,cols,count,cost


def encode(board,belief,t):
    """Rotation-equivariant action features. All information is local or public."""
    q,k,c,home,cash,tree=board
    carbon,conf,prev=belief
    n=len(q)
    left=299-t
    d,hd,w,cols,nt,price=indicators(board,t)
    own=q[:,0]
    dst=STEP[own]
    rows=np.arange(n)[:,None,None]
    dest_home=d[:,0][rows,dst]
    gh=hd[:,0,:,None]
    progress=gh-dest_home
    coll=(k[:,0,:,None]==1)
    planter=(k[:,0,:,None]==2)
    amount=c[:,0,:,None]
    stay=CHOICES==0
    other_base=d[:,1][rows,dst]==0
    on_base=dest_home==0
    # Information about every opponent who can enter the destination.
    risk=np.full((n,225),INF,'f')
    enemy=np.full_like(risk,-1.)
    victim=np.zeros_like(risk)
    rival=np.zeros_like(risk)
    ally=np.zeros_like(risk)
    for side,occ in ((0,ally),(1,rival)):
        i,j=np.nonzero(k[:,side]>0)
        occ[i,q[i,side,j]]=1.
    i,j=np.nonzero(k[:,1]==1)
    p=q[i,1,j]
    np.minimum.at(risk,(i[:,None],STEP[p]),c[i,1,j,None])
    enemy[i,p]=c[i,1,j]
    i,j=np.nonzero(k[:,1]==2)
    victim[i,q[i,1,j]]=1.
    light=risk[rows,dst]
    trap=(light<=amount)&coll
    threat=light<INF
    prey=enemy[rows,dst]
    kill=(prey>amount)| (victim[rows,dst]>0)
    space=(risk[:,STEP[:,1:]]>=INF).sum(2)[rows,dst]
    # Smooth whole-map target potentials around visible resources, enemy
    # planters and exposed loads. Derivatives distinguish approach from retreat.
    free=(tree==0)
    minefield=carbon*free/100.
    new=1.-conf
    rich=np.maximum(0,minefield-.17)*(.10+.90*conf)+.14*new
    rich*=1.-.75*ally
    around=carbon[:,STEP[:,1:]].sum(2)
    fertility=around/280
    steal=np.where(tree<0,np.maximum(.0,1.+tree/51),0.)
    # A planter uncovers the entire yield of the current cell. Prefer
    # unclaimed productive sites outside the enemy's immediate reach.
    cover=(tree[:,STEP[:,1:]]!=0).sum(2)
    crop=(carbon/(1.+.56*cover))[:,STEP[:,1:]].sum(2)
    shelter=np.minimum(1.,(risk[:,STEP[:,1:]]>=INF).sum(2)/3.)
    opportunity=((crop/155*free+.22*new)*(risk>=INF)+steal*1.25)*shelter
    chase=victim*.8+np.clip(enemy/110.,0,1.6)
    fields=np.concatenate((rich,opportunity,chase,ally),0).astype('f')@FIELD
    def gradient(field):
        v=field[rows,dst]
        return v-v[:,:,:1]
    harvest,orchard,hunt,crowd=[gradient(a) for a in np.split(fields,4)]
    now=tree[rows,dst]
    hostile=(tree<0)[:,RING].sum(2)[rows,dst]
    room=space/4.
    mineral=minefield[rows,dst]
    unseen=new[rows,dst]
    fatigue=prev[rows,dst]
    budget=cash[:,0,None,None]
    cost=price[:,None,None]
    can_invest=(budget>=cost)&(left>8)
    seed=free[rows,dst]&~on_base&~other_base
    seize=steal[rows,dst]
    back=np.clip((amount+9*gh-45)/55,0,1)
    back=np.maximum(back,(left<=gh+3)&(amount>0))
    due=(dest_home>left-1)&(amount>0)
    # Fixed action biases express local game mechanics, never fitted actions.
    # All learned residuals and the critic start from random parameters.
    prior=np.zeros((n,12,5),'f')
    collect=(~stay)*(2.25*harvest+.62*unseen+.9*mineral-1.05*fatigue-.42*crowd)
    gather=stay*(np.minimum(6.,mineral*10.5)-1.72)
    collect=(collect+gather)*(1-.82*back)
    collect+=back*(progress*2.85-1.8*stay)+on_base*(amount>1)*2.7
    collect+=(amount<3)*(1.65*hunt+kill*1.65-.45*trap)
    collect-=hostile*np.minimum(2,amount/65)+trap*(amount>0)*np.minimum(10.,2+amount/14)
    collect-=due*12
    danger=(light<=amount)&(amount>0)
    collect-=danger*14.
    # Push empty collectors through the other half, away from allied units.
    invasion=d[:,1][rows,dst]
    collect+=(amount<2)*(1.2*hunt+.28*(invasion[:,:,:1]-invasion))
    plant=(~stay)*(2.6*orchard+seize*2.8-1.1*fatigue-.5*crowd+1.3*(room-.5))
    profitable=(1.-.9625**min(45,left))*crop[rows,dst]-cost
    plant+=stay*np.where((now<0)&(budget>=20)&(left>3),7.,
                     np.where(seed&can_invest,np.clip(profitable/11.+.35,-6.,7.),-4.))
    plant-=threat*20.
    plant-=((space<2)&~threat)*3.0
    plant+=stay*seed*can_invest*(profitable>12)*(t<50)*1.3
    prior[:,:10]=np.where(coll,collect,plant)
    prior[:,:10][other_base]=-1e4
    f=np.zeros((n,12,5,N_FEATURES),'f')
    worker=f[:,:10]
    for i,v in enumerate((coll,planter,stay,amount/150,progress,gh/9,back,trap,threat,kill,
                         np.maximum(prey,0)/150,victim[rows,dst],room,hostile/4.,on_base,
                         mineral,unseen,fatigue,seize,now>0,now<0,harvest,orchard,hunt,crowd,
                         fertility[rows,dst],can_invest,cost/150.,np.minimum(2,budget/100),
                         due,np.clip(profitable/100,-2,2),stay*mineral,stay*seize,
                         np.minimum(1,left/35),left/299.,(w[:,0]-cols[:,0])[:,None,None]/3)):
        worker[...,i]=v
    for i,v in enumerate((shelter[rows,dst],crop[rows,dst]/180,threat*planter,
                          danger,seed,can_invest*seed*stay,profitable>12,
                          (invasion[:,:,:1]-invasion))):
        worker[...,44+i]=v
    # Recruitment is a separate decision at each depot, sharing residual weights.
    for side in range(2):
        depot=home[:,0,side]
        row=np.arange(n)
        danger=risk[row,depot]==0
        planters=w[:,0]-cols[:,0]
        for role in (1,2):
            out=f[:,10+side,role]
            out[:,36]=role==1
            out[:,37]=role==2
            out[:,38]=cols[:,0]/8.
            out[:,39]=planters/3.
            out[:,40]=np.minimum(1,cash[:,0]/120.)
            out[:,41]=min(1,left/40)
            out[:,42]=danger
            out[:,43]=np.minimum(1,price/150)
            urgency=np.where(cols[:,0]<2,6.,np.where(cols[:,0]<6,2.3,1.))
            # Hold funds for expansion when planters can invest. A second
            # planter is useful only after the economy supports it.
            tight=(cols[:,0]>=2)&(cash[:,0]<30+np.minimum(price,55))&(planters>0)
            urgency-=tight*np.where(cols[:,0]>=4,4.,2.)
            out[:,44]=tight
            out[:,45]=nt[:,0]/10.
            out[:,46]=nt[:,1]/10.
            out[:,47]=side
            forestry=np.select([cols[:,0]<2,planters==0,planters==1,planters==2],[-5.,6.,2.,-.7],-4.)
            forestry-=tight*4.
            prior[:,10+side,role]=((urgency if role==1 else forestry)-danger*3.3-
                                 (left<(14 if role==1 else 26))*6.)
    g=np.zeros((n,N_GLOBAL),'f')
    for i in (0,1):
        a=c[:,i]
        g[:,9*i:9*i+9]=np.stack((cols[:,i]/8,(w[:,i]-cols[:,i])/3,nt[:,i]/8,
            np.minimum(2,cash[:,i]/100),a.sum(1)/600,(a*(hd[:,i]<=2)).sum(1)/300,
            (a>70).sum(1)/6,hd[:,i].sum(1)/60,cash[:,i]/8000),axis=1)
    g[:,18:22]=np.stack((np.full(n,left/299),np.full(n,min(1,left/40)),np.minimum(2,price/100),
                       np.tanh((cash[:,0]-cash[:,1])/1200)),axis=1)
    g[:,22:]=np.stack((np.full(n,max(0,50-t)/50),np.mean(conf,1),
             (crop*(tree>0)).sum(1)/1000,(crop*(tree<0)).sum(1)/1000,
             (np.maximum(0,50-abs(tree))*(tree>0)).sum(1)/300,
             (np.maximum(0,50-abs(tree))*(tree<0)).sum(1)/300),1)
    return f,prior,g


def select(board,scores,rng=None,temp=1.):
    """Reserve destinations in order. Store the exact conditional masks for PPO."""
    q,k,_,home,cash,tree=board
    n=len(q)
    rows=np.arange(n)
    occupied=np.zeros((n,225),bool)
    i,j=np.nonzero(k[:,0])
    occupied[i,q[i,0,j]]=True
    logits=scores/temp
    masks=np.zeros_like(scores,dtype=bool)
    orders=np.zeros((n,12),np.int8)
    perturbed=logits.copy() if rng is None else logits+rng.gumbel(size=logits.shape)
    for slot in range(10):
        live=k[:,0,slot]>0
        p=q[:,0,slot]
        occupied[rows[live],p[live]]=False
        choices=STEP[p]
        allowed=~occupied[rows[:,None],choices] & (scores[:,slot]>-1000)&live[:,None]
        allowed[:,0]=True
        masks[:,slot]=allowed
        pick=np.where(allowed,perturbed[:,slot],-1e8).argmax(1)
        orders[:,slot]=pick
        occupied[rows[live],choices[rows,pick][live]]=True
    funds=cash[:,0].copy()
    count=(k[:,0]>0).sum(1)
    # Hiring executes before planting. Reserve affordable investment orders
    # in the same worker order as the game, without anticipating deliveries.
    here=tree[rows[:,None],q[:,0]]
    price=np.where((tree>0).any(1),20.+5*1.235**((tree!=0)&(abs(tree)<50)).sum(1),20.)
    free=(q[:,0,:,None]!=home.reshape(n,1,4)).all(2)
    invest=(orders[:,:10]==0)&(k[:,0]==2)&free&((here<=0)|(here==50))
    for slot in np.flatnonzero(invest.any(0)):
        cost=np.where((here[:,slot]<0)&(here[:,slot]>-50),20.,price)
        funds-=np.where(invest[:,slot]&(funds>=cost),cost,0.)
    for h in range(2):
        j=10+h
        allowed=(count<10)&(funds>=30)&~occupied[rows,home[:,0,h]]
        masks[:,j,0]=True
        masks[:,j,1:3]=allowed[:,None]
        pick=np.where(masks[:,j],perturbed[:,j],-1e8).argmax(1)
        orders[:,j]=pick
        funds-=30*(pick>0)
        count+=pick>0
    return orders,masks


def commands(team,orders):
    out={}
    for j,uid in enumerate(team[2]):
        if orders[j]:
            out[uid]=MOVES[orders[j]]
    for h,uid in enumerate(team[1]):
        if orders[10+h]:
            out[uid]=RECRUIT[orders[10+h]]
    return out

"""Imitation policy. Its inputs are the acting player's competition observation."""
import base64
import io
import numpy as np

ACTIONS=('NONE','UP','RIGHT','DOWN','LEFT')
RECRUIT=('NONE','RECCOLLECTOR','RECPLANTER')
R,C=np.divmod(np.arange(225),15)
LAND=np.stack([((R+y)%15)*15+(C+x)%15 for y,x in ((0,0),(-1,0),(0,1),(1,0),(0,-1))],axis=1)
DR=abs(R[:,None]-R)
DC=abs(C[:,None]-C)
DIST=np.minimum(DR,15-DR)+np.minimum(DC,15-DC)
NPLANES=44


def fresh():
    return {'last_seen':np.full(225,-1000), 'amount':np.zeros(225), 'previous':None}


def encode(obs,cfg,mem):
    t,side=obs['step'],obs['player']
    players=obs['players']
    out=np.zeros((NPLANES,225),np.float32)
    cap=max(1,cfg.get('maxCellCarbon',100))
    visible=np.zeros(225,bool)
    for pos,load,role in players[side][2].values():
        visible[[pos] if role=='COLLECTOR' else LAND[pos,1:]]=True
    carbon=np.array(obs['carbon'],dtype=np.float32)/cap
    mem['amount'][visible]=carbon[visible]
    mem['last_seen'][visible]=t
    elapsed=np.minimum(t-mem['last_seen'],80)
    out[0]=carbon
    out[1]=visible
    out[2]=np.minimum(1,mem['amount']*(1+cfg.get('regenRate',.03))**elapsed)
    out[3]=np.clip(1-elapsed/40,0,1)
    last=cfg.get('episodeSteps',300)-1
    out[4]=t/max(1,last)
    out[5]=np.clip((last-t)/25,0,1)
    for i,s in enumerate((side,1-side)):
        money,bases,workers,trees=players[s]
        out[6+i]=min(1,np.log1p(money)/9)
        z=out[8+18*i:26+18*i]
        homes=list(bases.values())
        z[0,homes]=1
        if homes:z[1,bases[sorted(bases)[0]]]=1
        if homes:z[2]=1-DIST[:,homes].min(1)/15
        old=mem['previous'][s][2] if mem['previous'] else {}
        collectors,loaded=[],[]
        for uid,(pos,cargo,role) in workers.items():
            if role=='COLLECTOR':
                collectors.append(pos)
                if cargo>=60:loaded.append(pos)
                z[3,pos]=1
                z[5,pos]=min(1,np.log1p(cargo)/7)
                z[6,pos]=cargo<30
            else:z[4,pos]=1
            if uid in old:
                d=np.flatnonzero(LAND[old[uid][0]]==pos)
                if len(d):z[10+int(d[0]),pos]=1
        for pos,age in trees.values():
            z[7,pos]=1
            z[8,pos]=max(0,1-age/max(1,cfg.get('treeLifespan',50)))
        z[9]=min(1,len(workers)/max(1,cfg.get('workerLimit',10)))
        if collectors:z[15]=1-DIST[:,collectors].min(1)/15
        if loaded:z[16]=1-DIST[:,loaded].min(1)/15
        z[17]=min(1,len(trees)/12)
    mem['previous']=players
    return np.clip(np.rint(out*100),0,100).astype(np.uint8).reshape(NPLANES,15,15)


def conv(x,kernel,bias):
    n=x.shape[0]
    padded=np.pad(x,((0,0),(1,1),(1,1)),mode='wrap')
    windows=np.lib.stride_tricks.sliding_window_view(padded,(3,3),axis=(1,2))
    blocks=windows.transpose(0,3,4,1,2).reshape(n*9,225)
    return (kernel.reshape(len(bias),-1)@blocks+bias[:,None]).reshape(-1,15,15)


def logits(x,style,weights):
    def layer(h,key):
        return conv(h,weights[key+'.weight'],weights[key+'.bias'])
    h=np.maximum(layer(x.astype(np.float32)*.01,'stem')+weights['style.weight'][style,:,None,None],0)
    for i in range(3):
        p=f'blocks.{i}.'
        z=np.maximum(layer(h,p+'first'),0)
        z+=(weights[p+'context.weight']@z.mean((1,2))+weights[p+'context.bias'])[:,None,None]
        h=np.maximum(h+layer(z,p+'second'),0)
    scores=weights['head.weight'].reshape(13,-1)@h.reshape(h.shape[0],225)+weights['head.bias'][:,None]
    return scores.T+weights['offset.weight'][style]


def rules(obs,cfg,previous):
    """Proposed actions are computed strictly before the opponent reveals its move."""
    t,side=obs['step'],obs['player']
    own,opp=obs['players'][side],obs['players'][1-side]
    homes=list(own[1].values())
    rest=cfg.get('episodeSteps',300)-1-t
    deadline,ambush={},{}
    foes=list(opp[2].values())
    for uid,(p,cargo,role) in own[2].items():
        if role!='COLLECTOR' or not homes:continue
        d=DIST[LAND[p]][:,homes].min(1)
        if t>0 and 1<=d[0]<=rest<=d[0]+2 and cargo>=60:
            choices=np.where(d<d[0])[0]
            if len(choices):deadline[uid]=list(map(int,choices))
        if cargo>=30:continue
        prey=[]
        for key,(target,load,r) in opp[2].items():
            if r!='COLLECTOR' or load<100 or DIST[p,target]>2:continue
            enemy_home=list(opp[1].values())
            travel=DIST[LAND[target]][:,enemy_home].min(1)
            directions=np.where(travel<travel[0])[0]
            if len(directions)!=1:continue
            intercept=int(LAND[target,directions[0]])
            if intercept in enemy_home:continue
            hit=np.flatnonzero(LAND[p]==intercept)
            if not len(hit):continue
            if any(v<=cargo and k=='COLLECTOR' and DIST[q,intercept]<=1 for q,v,k in foes):continue
            prey.append((load,int(hit[0])))
        if prey:ambush[uid]=[max(prey)[1]]
    return deadline,ambush


def propose(obs,cfg,scores,style,rule_config,previous):
    own=obs['players'][obs['player']]
    raw={}
    for uid,(p,_,role) in own[2].items():
        offset=0 if role=='COLLECTOR' else 5
        raw[uid]=int(np.argmax(scores[p,offset:offset+5]))
    for uid,p in own[1].items():raw[uid]=int(np.argmax(scores[p,10:13]))
    changed=dict(raw)
    opening,deadline,ambush=rule_config
    if obs['step']==0 and opening is not None and len(own[1])==len(opening):
        changed.update(zip(sorted(own[1]),opening))
    if deadline or ambush:
        d,a=rules(obs,cfg,previous)
        for active,choices in ((ambush,a),(deadline,d)):
            if active:
                for uid,ds in choices.items():
                    p=own[2][uid][0]
                    changed[uid]=max(ds,key=lambda v:scores[p,v])
    return raw,changed


def deploy(obs,cfg,scores,moves,allow_joint=False):
    own=obs['players'][obs['player']]
    acts={}
    reserved=set()
    cash=own[0]
    room=cfg.get('workerLimit',10)-len(own[2])
    for key,pos in sorted(own[1].items(),key=lambda row:-float(scores[row[1],10+moves[row[0]]]-scores[row[1],10])):
        a=moves[key]
        price=cfg.get('recCollectorCost' if a==1 else 'recPlanterCost',30)
        if a and room>0 and cash>=price:
            acts[key]=RECRUIT[a]
            room-=1
            cash-=price
            reserved.add(pos)
    carrier_banks={}
    closing=cfg.get('episodeSteps',300)-1-obs['step']<=20
    def priority(item):
        uid,(p,c,r)=item
        offset=0 if r=='COLLECTOR' else 5
        row=scores[p,offset:offset+5]
        return (int(c>=60 and LAND[p,moves[uid]] in own[1].values()),float(np.max(row)-np.partition(row,-2)[-2]))
    for uid,(p,cargo,role) in sorted(own[2].items(),key=priority,reverse=True):
        off=0 if role=='COLLECTOR' else 5
        ordered=[moves[uid],*np.argsort(-scores[p,off:off+5])]
        requested=int(LAND[p,moves[uid]])
        join=(allow_joint and closing and role=='COLLECTOR' and requested in carrier_banks
              and max(cargo,carrier_banks[requested])>0)
        a=moves[uid] if join else next((int(a) for a in ordered if int(LAND[p,a]) not in reserved),moves[uid])
        dest=int(LAND[p,a])
        if role=='COLLECTOR' and dest in own[1].values() and (dest not in reserved or join):
            carrier_banks[dest]=max(cargo,carrier_banks.get(dest,0))
        reserved.add(dest)
        if a:acts[uid]=ACTIONS[a]
    return acts


def agent(observation,configuration):
    global _MEM
    if configuration.get('size',15)!=15: return {}
    if observation['step']==0 or _MEM is None:_MEM=fresh()
    previous=_MEM['previous']
    x=encode(observation,configuration,_MEM)
    scores=logits(x,_STYLE,_WEIGHTS)
    _,moves=propose(observation,configuration,scores,_STYLE,_RULES[_STYLE],previous)
    return deploy(observation,configuration,scores,moves,_ALLOW_JOINT[_STYLE])


_MEM=None

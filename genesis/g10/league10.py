"""Exploratory team decisions against frozen full policies and current self-play snapshots."""
from concurrent.futures import ProcessPoolExecutor
from common10 import *
from zerosum_env.envs.carbon import carbon
from bundle10 import export

WIDTH=10


def init(folder,paths,stage):
    global v,root,files,version,manifest
    root,files,version=folder,dict(zip(HASH,paths)),stage
    manifest=json.loads((root/'manifest.json').read_bytes())
    src=folder/f'actor{stage}.py'
    v=benchmark.load_strategy('learner10',src,source=src.read_bytes())


def priors(obs,tracker,cfg):
    bel,known=tracker[0].update(obs)
    x,y,opp=v.encode_root_pair(obs,bel,known,tracker[1],cfg)
    mv,rc,_=v._NET.forward_batch(np.stack([x,y]))
    state=v.SimState.from_obs(obs,bel)
    return state,opp,mv,rc


def draw(obs,tracker,cfg,rng,style,save):
    s=int(obs['player'])
    b,opp,mv,rc=priors(obs,tracker,cfg)
    # Specialists bias their own move logits only, never access the other seat's orders.
    if style in ('harvest','pursuit'):
        for w,(p,c,k) in b.workers[s].items():
            if k!='COLLECTOR':
                continue
            if style=='harvest' and b.carbon[p]>28 and c<160:
                mv[0,0,p]+=1.65
            if style=='pursuit' and c<20:
                targets=[q for q,a,j in b.workers[1-s].values() if j=='COLLECTOR' and a>85 and v.RING_DIST[p][q]<6]
                if targets:
                    for a,q in enumerate((p,)+v.NB4[p]):
                        mv[0,a,p]-=1.6*min(v.RING_DIST[q][z] for z in targets)
    enemy=v.decode_actions(opp,mv[1],rc[1],cfg)
    mine=v.decode_actions(obs,mv[0],rc[0],cfg)
    if style in ('harvest','pursuit'):
        return mine,None
    beam=v._plans(b,s,mv[0],rc[0],enemy,cfg,WIDTH)
    if not beam:
        beam=[(mine,0.)]
    if v._valid(b,s,mine) and not any(cmd==mine for cmd,_ in beam[:WIDTH]):
        beam.insert(0,(mine,beam[0][1]))
    beam=beam[:WIDTH]
    nxt=[v._step(b,s,a,enemy,cfg) for a,_ in beam]
    pairs=np.array([v._asset_pair(u,cfg) for u in nxt],np.float32)
    if s==1:
        pairs=pairs[:,::-1].copy()
    raw=v._forecast(pairs,v._V2_PARAMS)
    old=raw[:,0]*39+raw[:,1]*247.5+raw[:,2]*195
    val=v._g10_future(raw[:,7:])
    cash=np.array([u.cash[s]-u.cash[1-s] for u in nxt])
    eco=np.array([v._economic(u,s,cfg) for u in nxt])-cash
    # Fixed prior + learned Q(s,a). Policy-gradient updates use the identical
    # logit formula and the frozen behavior log probabilities.
    blend=min(1.,max(0.,(298-b.step)/18.))
    offset=(cash+.22*eco+blend*.31*old)/25.+.87*np.array([a-beam[0][1] for _,a in beam])
    offset-=offset[0]
    coef=blend*.47/25.
    logits=offset+coef*val
    prob=np.exp(logits-logits.max())
    prob/=prob.sum()
    choice=int(rng.choice(len(beam),p=prob))
    sample=None
    if save and 75<=b.step<=230 and len(beam)>1:
        x=np.zeros((WIDTH,2,52),np.float32)
        x[:len(beam)]=pairs
        c=np.full(WIDTH,-1e5,np.float32)
        c[:len(beam)]=offset
        sample=(x,c,coef,choice,np.log(prob[choice]))
    return beam[choice][0],sample


def act(st,env,cmd):
    for s in (0,1):
        benchmark.validate_actions(cmd[s],st[0].observation.players[s])
        st[s].action=cmd[s]
    carbon.compute_next_board(st,env)
    return [p[0] for p in st[0].observation.players]


def episode(task):
    idx,job=task
    side,style,start,end=map(job.get,('side','opponent','start','end'))
    rng=np.random.default_rng(110047+version*180+idx)
    st,env=benchmark.new_game(job['seed'],300)
    cfg=env.configuration
    bases=[q for p in st[0].observation.players for q in p[1].values()]
    tracks=[(v.BeliefTracker(i,bases),v.HistoryTracker()) for i in (0,1)]
    rival=None
    if style in files:
        path=files[style]
        rival=benchmark.load_strategy('opponent10',path,source=path.read_bytes())
        rival._TRACKER=rival.BeliefTracker(1-side,bases)
        rival._HIST=rival.HistoryTracker()
        row=manifest[job['index']]
        assert row['split']=='train'
        path=Path(json.loads((root/'local_paths.json').read_bytes())[row['source']])/row['file']
        assert digest(path)==row['sha256']
        frames=json.loads(gzip.decompress(path.read_bytes()))['steps']
        st[0].observation.full_carbon=frames[0][0]['observation']['full_carbon']
        assert layout(st[0].observation)==row['layout']
        for t in range(start):
            for k,(tr,h) in ((side,tracks[side]),(1-side,(rival._TRACKER,rival._HIST))):
                ob=benchmark.observe(st,k,t)
                tr.update(ob)
                h.update(ob['players'],k)
            act(st,env,[z['action'] or {} for z in frames[t+1]])
        assert st[0].observation.players==frames[start][0]['observation']['players']
        del frames
    history=[];features=[];cash=[];banks=[];trees=[];actions=[]
    for t in range(start,end):
        before=st[0].observation.players
        margin=before[side][0]-before[1-side][0]
        cash.append(margin)
        orders=[None,None]
        ob=benchmark.observe(st,side,t)
        orders[side],sample=draw(ob,tracks[side],cfg,rng,'actor',True)
        if sample:
            actions.append((len(features),*sample))
        state=v.SimState.from_obs(ob,tracks[side][0].bel)
        features.append(v._asset_pair(state,cfg)[::1-2*side])
        view=benchmark.observe(st,1-side,t)
        if rival is None:
            orders[1-side],_=draw(view,tracks[1-side],cfg,rng,style,False)
        else:
            orders[1-side]=rival.agent(view,cfg)
        homes={q:(1 if i==side else -1) for i,p in enumerate(before) for q in p[1].values()}
        deposit=hire=0.
        for j,(money,hubs,crew,_) in enumerate(before):
            for w,(p,b,k) in crew.items():
                deposit+=b*homes.get(v.move_pos(p,v.ACT_TO_IDX[orders[j].get(w)]),0)
            size=len(crew)
            for bid in hubs:
                if bid in orders[j] and money>=30 and size<10:
                    hire+=30*(1 if j==side else -1)
                    money-=30
                    size+=1
        funds=act(st,env,orders)
        history.append([orders,funds])
        banks.append(deposit)
        trees.append(funds[side]-funds[1-side]-margin-deposit+hire)
        if any(p.status!='ACTIVE' for p in st):
            break
    cash.append(funds[side]-funds[1-side])
    n=len(history)
    state=np.asarray(features,np.float32)
    vpred=v._g10_future(v._g10_eval(state,v._G10_NET))
    cash=np.array(cash)
    full=start+n==299
    y=labels(cash,banks,trees)
    mask=np.ones_like(y)
    if not full:
        for col,d in enumerate((10,30,60,299,60,60,299)):
            mask[max(0,n-d+1):,col]=0
    # 20-step return with an on-policy value bootstrap, oriented to learner.
    chosen=[]
    for t,x,c,coef,a,lp in actions:
        if t+20>=n and not full:
            continue
        u=min(t+20,n)
        adv=(cash[u]-cash[t]+(vpred[u] if u<n else 0.)-vpred[t])/240.
        chosen.append((x,c,coef,a,lp,float(np.clip(adv,-3.,3.))))
    dest=root/f'rl{version}_{idx}.npz'
    np.savez(dest,x=state,y=y,mask=mask,cash=cash[:-1],**{f'p{i}':np.array(col) for i,col in enumerate(zip(*chosen))})
    return dict(**job,version=version,job=idx,steps=history,policy_samples=len(chosen),full=full,
                start_margin=cash[0],end_margin=cash[-1],end_status=[p.status for p in st])


def collect(folder,paths,stage,smoke=False):
    check(paths)
    spec=json.loads((folder/'protocol.json').read_bytes())
    assert spec['manifest']==digest(folder/'manifest.json')
    export(paths[1],folder,stage,folder/f'actor{stage}.py')
    jobs=list(enumerate(spec['train'][stage]))
    if smoke:
        init(folder,paths,stage)
        for k in ('G4','G6','kailang','G8','self'):
            job=next(j for i,j in jobs if j['opponent']==k)
            r=episode((100,dict(job,end=job['start']+2)))
            assert len(r['steps'])==2
        print('five policy interfaces OK')
        return
    with ProcessPoolExecutor(8,initializer=init,initargs=(folder,paths,stage)) as pool:
        rows=list(pool.map(episode,jobs))
    assert len(rows)==len(jobs)
    packed(folder/f'rollouts{stage}.jsonl.gz',rows)


if __name__=='__main__':
    collect(Path(sys.argv[1]),list(map(Path,sys.argv[3:7])),int(sys.argv[2]),'--smoke' in sys.argv)

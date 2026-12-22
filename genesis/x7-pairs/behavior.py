"""Direction-equivariant residual features. Neither future commands nor hidden ground truth enter these routines."""
from common import *
from forecast import ADJ


def vectors(past, i, logits, provisional, root, t):
    # A candidate move gets the same feature function irrespective of its cardinal direction.
    M=frozen.M
    me,foe=past[-1][i],past[-1][1-i]
    enemies=fleet(foe)
    home=list(me[1].values())
    away=list(foe[1].values())
    ours={q for q,z,k in me[2].values()}
    goals={q:a for q,a in foe[3].values()}
    trees={q:a for q,a in me[3].values()}
    def near(q,sites):
        return min((D[q][p] for p in sites),default=15)
    # History of this team's public style: camping, activity, tree investment, losses.
    hist=past[-7:]
    camping=sum(any(c<=10 and near(q,away)<=1 for q,c in fleet(p[i]).values()) for p in hist)
    planting=sum(len(set(b[i][3])-set(a[i][3])) for a,b in zip(hist,hist[1:]))
    losses=sum(len(set(a[i][2])-set(b[i][2])) for a,b in zip(hist,hist[1:]))
    light=[q for q,c in enemies.values() if c<=10]
    starts=[q for q,c in enemies.values() if c>60]
    ids,features=[],[]
    for u,(q,c,k) in me[2].items():
        is_planter=k=='PLANTER'
        prev=hist[-2][i][2].get(u,(q,0,None))[0]
        prev2=hist[-3][i][2].get(u,(prev,0,None))[0]
        r,cc=divmod(q,15)
        lv=logits[:,r,cc]
        best=float(max(lv))
        prior=M.STR_TO_DIR[provisional.get(u)]
        opp=[(x,b) for x,b in enemies.values() if D[q][x]<=3]
        home0=near(q,home)
        away0=near(q,away)
        directions=[]
        for d,x in enumerate(M.MOVE_TUP[q]):
            dest=int(x)
            danger=sum(D[dest][y]<=1 and (is_planter or b<=c) for y,b in opp)
            catch=max([b for y,b in opp if D[dest][y]<=1 and c<b and not is_planter],default=0.)
            carry_on=(q!=prev and D[prev][dest]==2 and M.MOVE_TUP[prev][d]==q)
            directions.append([
                max(-12,float(lv[d])-best),int((lv>lv[d]).sum()),d==prior,root,t/299,
                is_planter,c==0,min(c,300)/100,d==0,prev==q,carry_on,
                dest==prev,dest==prev2,near(dest,home)-home0,near(dest,away)-away0,
                home0,away0,dest in home,dest in away,dest in ours and dest!=q,
                danger,min(300,catch)/100,near(dest,light),near(dest,starts),
                near(dest,goals),near(dest,trees),dest in goals,dest in trees,
                goals.get(dest,0)/50,trees.get(dest,0)/50,
                min(me[0],100)/100,len(me[2]),camping,planting,losses,
                sum(v in ours for v in ADJ[dest]), min(299-t,30)/30])
        ids.append(u)
        features.append(directions)
    return ids,features


def raw(worlds, syms, j, known):
    M=frozen.M
    planes=M.fast_encode_batch_v10(worlds*2,[0]*len(worlds)+[1]*len(worlds),
                                   known if j==0 else M._ONES_KNOWN,{})
    return logits_for(planes,syms*2,j)


def logits_for(planes,syms,j):
    M=frozen.M
    net=M._NET_MAIN if j==0 else M._NET_ROLL
    x=np.stack([M.d4_forward_grid(p,k) for p,k in zip(planes,syms)])
    w,_,b,*_=net.forward(x,need_policy=True,need_value=False,need_carbon=False)
    return [(M.d4_inverse_worker_logits(a,k),M.d4_inverse_grid(z,k)) for a,z,k in zip(w,b,syms)]


def examples(job):
    m,g=job
    M=frozen.M
    book=open_game(job)
    actual=orders(m,g)
    viewer=m['game']%2
    i=1-viewer
    tr=M.ExactMapTracker(viewer,{})
    frames=[]
    previous=None
    # One orientation and both frozen decoders per time point. Sample before looking at actions.
    for t in range(m['turns']):
        obs=view(book,t,viewer)
        soil=tr.update(obs)
        if t>=10 and (t+m['game'])%14==0 and obs['players'][i][2]:
            st=M.SimState.from_obs(obs,carbon_override=soil.tolist(),prev_obs=previous)
            frames.append((t,st,tr.known.copy(),(t//14+m['game'])%8))
        previous=obs
    result=[]
    for j in (0,1):
        for ix in range(0,len(frames),12):
            bunch=frames[ix:ix+12]
            planes=[M.fast_encode_state_v10(st,i,known if j==0 else M._ONES_KNOWN,{})
                    for t,st,known,k in bunch]
            logits=logits_for(planes,[r[-1] for r in bunch],j)
            for (t,st,_,_), (w,b) in zip(bunch,logits):
                cmd=M.fast_rollout_decode_v10(st,i,w,b,{})
                ids,values=vectors(book.frames[t-6:t+1],i,w,cmd,j==0,t)
                for u,x in zip(ids,values):
                    y=M.STR_TO_DIR[actual[t][i].get(u)]
                    q=book.frames[t][i][2][u][0]
                    result.append((m['game'],t,j,q,x,w[:,q//15,q%15].copy(),y))
    if not result:
        return None
    return [np.asarray(a,dtype=np.float32 if ix in (4,5) else np.int32)
            for ix,a in enumerate(zip(*result))]


def extract(k,folder,sparse,checkdir):
    check()
    assert sha(k)==K
    games=list(get_data((sparse,checkdir),{'train','validation'}))
    with ProcessPoolExecutor(4,initializer=frozen.initialize,initargs=(k,)) as pool:
        for part in ('train','validation'):
            jobs=[r for r in games if r[0]['part']==part]
            chunks=[r for r in pool.map(examples,jobs,chunksize=3) if r]
            arrays={n:np.concatenate(x) for n,x in zip(('game','t','j','q','x','l','y'),zip(*chunks))}
            assert np.isfinite(arrays['x']).all() and np.isfinite(arrays['l']).all()
            np.savez(folder/(part+'.npz'),**arrays)


if __name__=='__main__':
    extract(*map(Path,sys.argv[1:]))

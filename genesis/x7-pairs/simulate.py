"""Matched simulations. Only the other team's worker logits change. No future order reaches rollout()."""
from common import *
from behavior import vectors,raw
from adapt import adapter
from lanes import H


def init(k):
    global adjust
    frozen.initialize(k)
    adjust=adapter(OUT/'opponent.npz')


def orders_at(states,syms,j,known,hist,i,modified):
    M=frozen.M
    logits=raw(states,syms,j,known)
    actions=[]
    for n,st in enumerate(states):
        one=[]
        for seat in (0,1):
            w,b=logits[n+seat*len(states)]
            provisional=M.fast_rollout_decode_v10(st,seat,w,b,{})
            if modified[n] and seat!=i and not st.done:
                ids,z=vectors(hist[n],seat,w,provisional,j==0,st.step)
                if ids:
                    delta=adjust(z)
                    w=w.copy()
                    for u,c in zip(ids,delta):
                        q=hist[n][-1][seat][2][u][0]
                        w[:,q//15,q%15]+=c
                    provisional=M.fast_rollout_decode_v10(st,seat,w,b,{})
            one.append(provisional)
        actions.append(one)
    return actions


def rollout(history,choices):
    M=frozen.M
    i=history[-1]['player']
    assert all(o['step']==j and o['player']==i and 'full_carbon' not in o for j,o in enumerate(history))
    tracker=M.ExactMapTracker(i,{})
    for obs in history:
        soil=tracker.update(obs)
    root=M.SimState.from_obs(history[-1],carbon_override=soil.tolist(),prev_obs=history[-2])
    sim=M.FastCarbonSim({})
    order_count=len(choices)
    batch=order_count*8
    # Equal eight orientations for each arm. Keep old and new in identical-sized batches.
    start=[o['players'] for o in history[-7:]]
    ids=sorted(start[-1][1-i][2])
    output=[]
    for changed in (False,True):
        sims=[root.clone() for _ in range(batch)]
        paths=[start.copy() for _ in range(batch)]
        for j in range(6):
            n=8 if not j else batch
            orders=orders_at(sims[:n],list(range(8))*(n//8),j,tracker.known,paths,i,[changed]*n)
            if not j:
                moves=[[M.STR_TO_DIR[o[1-i].get(u)] for u in ids] for o in orders]
            for k,st in enumerate(sims):
                command=orders[k%n].copy()
                if not j and choices[k//8] is not None:
                    command[i]=choices[k//8].copy()
                if not st.done:
                    sims[k]=sim.step_inplace(st,*command)
                paths[k].append(frozen.players(sims[k]))
        checked=[]
        for st,path in zip(sims,paths):
            q=path[-1][1-i][2]
            where=[q.get(u,(-1,))[0] for u in ids]
            metrics=frozen.measures(path[-7:])[[i,1-i]]
            result=dict(loc=where,metrics=metrics.round(6).tolist())
            if order_count==2:
                income={tree.tid:tree.last_abs for tree in st.trees}
                result['input']=inputs_for_value(path[-7:],income,st.step)[[i,1-i]].tolist()
            checked.append(result)
        output.append(dict(moves=moves,leaves=checked))
    return ids,output


def observed(b,t,i,ids):
    crew=b.frames[t+6][1-i][2]
    loc=[crew.get(u,(-1,))[0] for u in ids]
    deposits=b.old_receipts(t+6,[5])[5]
    return dict(loc=loc,metrics=frozen.measures(b.frames[t:t+7])[[i,1-i]].round(6).tolist(),
                paid=[deposits[i],deposits[1-i]])


def windows(job):
    m,g=job
    b=open_game(job)
    truth=orders(m,g)
    out=[]
    for n,a in enumerate((30,115,200)):
        t=a+int(digest('slot|'+str(m['game'])+'|'+str(n))[:8],16)%50
        if t+11>m['turns']:
            continue
        i=(n+m['game'])%2
        ids,result=rollout([view(b,k,i) for k in range(t+1)],(None,))
        actual=observed(b,t,i,ids)
        actual['moves']=[frozen.M.STR_TO_DIR[truth[t][1-i].get(u)] for u in ids]
        out.append(dict(game=m['game'],source=m['split'],seed=m['seed'],t=t,side=i,ids=ids,
                        predictions=result,actual=[actual]))
    return out


def fork(job):
    m,prefix,arms,initial=job
    t,i=m['t'],m['side']
    def at_root():
        b=Book(m['seed'])
        if initial is not None:
            b.s[0].observation.full_carbon=initial
        for a,c in prefix:
            b.append(a,c)
        return b
    b=at_root()
    h=[view(b,k,i) for k in range(t+1)]
    choices=[arm[0][0][i] for arm in arms]
    ids,guess=rollout(h,choices)
    targets=[]
    for arm in arms:
        future=at_root()
        for act,cash in arm:
            future.append(act,cash)
        actual=observed(future,t,i,ids)
        actual['moves']=[frozen.M.STR_TO_DIR[arm[0][0][1-i].get(u)] for u in ids]
        actual['margin']=round(future.frames[-1][i][0]-future.frames[-1][1-i][0],5)
        targets.append(actual)
    return dict(**m,ids=ids,choices=choices,predictions=guess,actual=targets)


def run(k,sparse,checkdir):
    check()
    assert sha(k)==K and sha(OUT/'opponent.npz')==read(OUT/'opponent.json')['weights']
    jobs=load_pairs()
    assert [m for m,*_ in jobs]==read(OUT/'roots.json')
    fixed=list(records(BASE/'decisions.jsonl.gz'))
    test=list(get_data((sparse,checkdir),{'test'}))
    with ProcessPoolExecutor(4,initializer=init,initargs=(k,)) as pool:
        todo=[pool.submit(fork,j) for j in jobs]
        data=list(pool.map(windows,test,chunksize=2))
        pairs=[j.result() for j in todo]
    save(OUT/'replays.jsonl.gz',[row for batch in data for row in batch])
    save(OUT/'pairs.jsonl.gz',pairs)
    for r,x in zip(pairs,fixed):
        assert all(r[f]==x[f] for f in ('seed','side','case','t','panel'))
        assert r['choices']==[arm['choice'] for arm in x['arms']]
        old=[l['metrics'] for l in r['predictions'][0]['leaves']]
        np.testing.assert_allclose(np.asarray(old).reshape(2,8,2,4),
                                   [arm['worlds'] for arm in x['arms']],atol=.0001)
        assert abs((r['actual'][1]['margin']-r['actual'][0]['margin'])-
                   sum((1-2*j)*(a['final'][1]-a['final'][0]) for j,a in enumerate(x['arms'])))<.0001


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

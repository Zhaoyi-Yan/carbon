"""No archive, true future or opponent orders in the forecast API."""
from source import np, D, fleet, predict2, H, load

def initialize(path):
    global M
    M = load(path)


def players(st):
    pair = [[st.cash[i],dict(st.bases[i]),{},{}] for i in (0,1)]
    for w in st.workers:
        pair[w.owner][2][w.wid] = [w.pos,w.cargo,'COLLECTOR' if w.is_collector else 'PLANTER']
    for u in st.trees:
        pair[u.owner][3][u.tid] = [u.pos,u.age]
    return pair


def measures(hist):
    p = hist[-1]
    bank = predict2(hist[-7:])['final'][H.index(5)]
    out = []
    for i in (0,1):
        enemies = fleet(p[1-i]).values()
        press = sum(any(z<=10 and D[q][b]<=1 for q,z in enemies) for b in p[i][1].values())
        out.append([p[i][0], sum(v for _,v in fleet(p[i]).values()), press, sum(bank[2*i:2*i+2])])
    return np.array(out,dtype=float)


def commands(worlds, syms, step, known):
    # Fixed, shared orientation per trajectory, not a fresh random sample on each arm.
    states = worlds*2
    sides = [0]*len(worlds)+[1]*len(worlds)
    planes = M.fast_encode_batch_v10(states,sides,known if step==0 else M._ONES_KNOWN,{})
    grid = np.stack([M.d4_forward_grid(a,k) for a,k in zip(planes,syms*2)])
    model = M._NET_MAIN if step == 0 else M._NET_ROLL
    w,_,b,*_ = model.forward(grid,need_policy=True,need_value=False,need_carbon=False)
    acts = [M.fast_rollout_decode_v10(st,side,M.d4_inverse_worker_logits(w[j],k),
                                     M.d4_inverse_grid(b[j],k),{})
            for j,(st,side,k) in enumerate(zip(states,sides,syms*2))]
    return [list(x) for x in zip(acts[:len(worlds)],acts[len(worlds):])]


def forecast(history, choices=(None,)):
    i = history[-1]['player']
    assert len(history)>=7 and all(v['step']==j and v['player']==i for j,v in enumerate(history))
    tr = M.ExactMapTracker(i,{})
    for o in history:
        soil = tr.update(o)
    origin = M.SimState.from_obs(history[-1],carbon_override=soil.tolist(),prev_obs=history[-2])
    sim = M.FastCarbonSim({})
    syms = list(range(8))
    worlds = [origin.clone() for _ in range(len(choices)*8)]
    prefix = [o['players'] for o in history[-7:]]
    histories = [prefix.copy() for _ in worlds]
    first = commands(worlds[:8],syms,0,tr.known)
    snapshots = {}
    for j in range(6):
        if j:
            acts = commands(worlds,syms*len(choices),j,tr.known)
        for n,state in enumerate(worlds):
            if not j:
                order = first[n%8].copy()
                if choices[n//8] is not None:
                    order[i] = choices[n//8].copy()
            else:
                order = acts[n]
            if not state.done:
                worlds[n] = sim.step_inplace(state,*order)
            histories[n].append(players(worlds[n]))
        if j in (0,5):
            a = np.stack([measures(p) for p in histories]).reshape(len(choices),8,2,4)
            snapshots[j+1] = a[:,:,[i,1-i],:]
    return snapshots

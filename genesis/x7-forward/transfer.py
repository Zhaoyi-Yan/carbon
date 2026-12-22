"""Use only the simulated six-turn leaves, never the actual intervening commands, to rank the old pairs."""
from source import *
import predict as simulation
from samples import FIELDS, inputs_for_value


def reproduce(job):
    m,prefix,choices = job
    i,t = m['side'],m['t']
    b = playlog(m['seed'],prefix)
    h = [view(b,j,i) for j in range(t+1)]
    M = simulation.M
    tracker = M.ExactMapTracker(i,{})
    for obs in h:
        soil = tracker.update(obs)
    root = M.SimState.from_obs(h[-1],carbon_override=soil.tolist(),prev_obs=h[-2])
    sim = M.FastCarbonSim({})
    states = [root.clone() for _ in range(16)]
    path = [[h[-1]['players']] for _ in states]
    for j in range(6):
        if j==0:
            orders = simulation.commands(states[:8],list(range(8)),0,tracker.known)
        else:
            orders = simulation.commands(states,list(range(8))*2,j,tracker.known)
        for k,st in enumerate(states):
            pair = orders[k if j else k%8].copy()
            if j==0:
                pair[i] = choices[k//8].copy()
            if not st.done:
                states[k] = sim.step_inplace(st,*pair)
            path[k].append(simulation.players(states[k]))
    features,checks = [],[]
    for hist,st in zip(path,states):
        income = {u.tid:u.last_abs for u in st.trees}
        features.append(inputs_for_value(hist,income,t+6)[[i,1-i]])
        checks.append(simulation.measures(hist)[[i,1-i]])
    return np.array(features),np.array(checks)


def main(k):
    file = OUT/'value.npz'
    assert sha(file)==read(OUT/'fit.json')['weights'] and sha(k)==K
    decisions = list(records(OUT/'decisions.jsonl.gz'))
    plan = dict(weights=sha(file), script=sha(Path(__file__)),n=len(decisions),policy=K,
        primary='simulated cash at +6 and network net14, equal mean over eight orientations',
        secondary='simulated cash at +6 and network old5',
        context='post-gate diagnostic; reused gate roots for transfer only. No model selection.')
    write(OUT/'transfer_plan.json',plan)
    jobs = []
    for (m,prefix,arms),r in zip(rows_for_forks(),decisions):
        assert all(m[x]==r[x] for x in ('panel','case','side','seed','t'))
        choices = [a[0][0][m['side']] for a in arms]
        assert choices==[a['choice'] for a in r['arms']]
        jobs.append((m,prefix,choices))
    assert len(jobs)==190
    with ProcessPoolExecutor(4,initializer=simulation.initialize,initargs=(k,)) as pool:
        xs,check = map(np.stack,zip(*pool.map(reproduce,jobs,chunksize=2)))
    stored = np.array([[a['worlds'] for a in r['arms']] for r in decisions])
    np.testing.assert_allclose(check.reshape(stored.shape),stored,rtol=1e-5,atol=2e-4)
    from model import load_model
    _, infer = load_model(file,'mps')
    scores = infer(xs.reshape(-1,2,xs.shape[-1])).reshape(190,2,8,2,len(FIELDS))
    assert np.isfinite(scores).all()
    np.savez_compressed(OUT/'leaves.npz',pred=scores)
    print('Reconstructed all 3040 forecast leaves and evaluated the frozen network.')


if __name__=='__main__':
    main(Path(sys.argv[1]))

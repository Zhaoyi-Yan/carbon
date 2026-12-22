"""Replay complete observation history; test the timed decision window and terminal guards."""
import resource
import time
from selfplay9 import Path, sys, benchmark, json, np, save, sha


def check(file,fixture):
    start = time.perf_counter()
    m = benchmark.load_strategy('candidate9', file, source=file.read_bytes())
    init = time.perf_counter()-start
    timings = []
    counts = []
    with fixture.open() as f:
        source,cfg = json.loads(next(f))
        for t,line in enumerate(f):
            obs = json.loads(line)
            assert obs['step']==t
            if 0<t<275:
                m._AGENT.tracker.update(obs)
                m._AGENT._x8_older,m._AGENT.prev_obs=m._AGENT.prev_obs,obs
                continue
            begin = time.perf_counter()
            act = m.agent(obs,cfg)
            timings.append(time.perf_counter()-begin)
            benchmark.validate_actions(act,obs['players'][obs['player']])
            counts.append(m._RUNTIME['last_stats']['x9_leaves'])
            if t<277 or t==298:
                assert counts[-1]==0
            if t==282:
                st=m.SimState.from_obs(obs)
                x=np.asarray([m._x9_features(st)],np.float32)
                v=m._x9_forward(x,m._X9_WEIGHTS)
                assert np.isfinite(v).all()
                np.testing.assert_allclose(v,-m._x9_forward(x[:,::-1],m._X9_WEIGHTS),atol=.001)
                a=np.array([[50.,10.],[-50.,-10.]])
                m._x9_rank(m._AGENT,[st]*4,a,0,None,None)
                assert np.array_equal(a,[[50.,10.],[-50.,-10.]])
    mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024)
    assert t==298 and mib<960 and init<20 and sum(counts)>0 and max(timings)<1
    report=dict(sha256=sha(file),fixture=source,fixture_sha256=sha(fixture),load_s=init,peak_mib=mib,
                calls=[0,*range(275,299)],seconds=timings,leaves=counts)
    save(file.parent/'checks.json',report)
    print(len(timings),sum(counts),max(timings))


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))

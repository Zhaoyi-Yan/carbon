"""Standalone import and official-action fixture, with CPU prediction and seat checks."""
from pathlib import Path
import sys
import time
import json
import numpy as np
from build8 import HERE,sha
sys.path.insert(1,str(HERE.parent.parent))
import benchmark
benchmark.limit_math_threads()


def snapshot():
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024),3)


def run(file,fixture,smoke):
    begin=time.perf_counter()
    bot=benchmark.load_strategy('x8_fresh',file,source=file.read_bytes())
    init=time.perf_counter()-begin
    assert init<20
    stats=[]
    with fixture.open() as f:
        source,cfg=json.loads(next(f))
        for t,line in enumerate(f):
            if smoke and t not in (0,1,2,20,56,107,177,232,265,282,298):
                continue
            obs=json.loads(line)
            start=time.perf_counter()
            order=bot.agent(obs,cfg)
            elapsed=time.perf_counter()-start
            benchmark.validate_actions(order,obs['players'][obs['player']])
            row=bot._RUNTIME['last_stats']
            stats.append((elapsed,row['x8_tables'],row['x8_leaves'],row.get('d_reached',0)))
            if t in (0,56,177,282):
                st=bot.SimState.from_obs(obs)
                original=bot._x8_public(obs['players'],obs['trees'])
                assert bot._x8_sim(st)==original
                hist=bot._x8_history(obs['players'],obs['players'])
                x=bot._x8_features(original,t,hist)
                assert bot._x8_features(original[::-1],t,hist[::-1])==x[::-1]
                assert np.isfinite(bot._x8_forward(np.asarray([x],'f'),bot._X8_WEIGHTS)).all()
                pay=np.asarray([[50.,-50.],[10.,-10.]])
                bot._x8_rank([st]*4,pay,0,hist)
                assert np.array_equal(pay,[[50.,-50.],[10.,-10.]])
    a,b,c,d=np.asarray(stats).T
    result=dict(sha256=sha(file),fixture=source,fixture_sha256=sha(fixture),load_s=init,
                steps=len(a),max_ms=float(a.max()*1000),mean_ms=float(a.mean()*1000),
                slow=int((a>1).sum()),peak_mib=snapshot(),calls=int(b.sum()),leaves=int(c.sum()),
                steps_using_x8=int((c>0).sum()),mean_depth=float(d.mean()))
    assert result['peak_mib']<960 and c.sum()>0
    if not smoke:
        assert len(a)==299 and result['slow']==0 and result['steps_using_x8']>200
        output=file.parent/'checks.json'
        output.write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),'--smoke' in sys.argv)

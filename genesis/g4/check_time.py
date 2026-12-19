"""Run all masked fixture steps in an isolated process once before the arena."""
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from common import benchmark
from profile_memory import snapshot


def run(path,fixture):
    result=dict(platform=sys.platform,strategy=path.name,before=snapshot())
    with fixture.open() as f:
        result['fixture'],cfg=json.loads(next(f))
        start=time.perf_counter()
        raw=path.read_bytes()
        policy=benchmark.load_strategy('profiled_g4',path,source=raw)
        result.update(load_s=time.perf_counter()-start,loaded=snapshot(),sha256=hashlib.sha256(raw).hexdigest())
        times=[]
        for line in f:
            ob=json.loads(line)
            start=time.perf_counter()
            cmd=policy.agent(ob,cfg)
            times.append(time.perf_counter()-start)
            benchmark.validate_actions(cmd,ob['players'][0])
            if len(times)==10:
                result['warm']=snapshot()
    assert len(times)==299 and policy._G4_TRACE['turns']==299
    result.update(steps=len(times),end=snapshot(),mean_ms=statistics.mean(times)*1000,
                  p95_ms=sorted(times)[284]*1000,max_ms=max(times)*1000,
                  slow=sum(t>1 for t in times),search=policy._G4_TRACE)
    (path.parent/'memory.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
    assert result['slow']==0 and result['end']['peak_mib']<512 and result['load_s']<20


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))

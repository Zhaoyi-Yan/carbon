"""Rebuild the actor from the pinned pure parent and replay the frozen arena evidence."""
from core import *
import build, audit

def verify():
    plan=read(E/'plan.json'); sched=read(E/'schedule.json')
    meta=read(E/'delivery.json');fit=read(E/'fit.json')
    hashes=read(E/'fit-plan.json')
    assert sched['script']==sha(HERE/'arena10.py')
    assert hashes['script']==sha(HERE/'train.py') and hashes['core']==sha(HERE/'core.py')
    assert hashes['collector']==sha(HERE/'rollout.py') and hashes['plan']==sha(E/'plan.json')
    assert fit['chosen']==min(fit['epochs'],key=lambda row:row['loss'])['epoch']
    assert fit['plan']==sha(E/'fit-plan.json') and fit['sample_hash']==sha(E/'samples.json')
    assert len({m['layout'] for m in plan['maps']})==len({m['seed'] for m in plan['maps']})==346
    assert {m['seed'] for m in plan['maps'] if m['split']!='arena'}=={r['seed'] for r in read(E/'samples.json')}
    assert sched['hashes']=={'X10':meta['sha256'],'X8-safe':X8,'Tingchao':K,'PPO-v373-net':MODEL}
    seeds=[m['seed'] for m in plan['maps'] if m['split']=='arena']
    expected=[(foe,seed,seat) for foe in audit.FOES for seed in seeds[:10 if foe==audit.FOES[2] else 5] for seat in (0,1)]
    assert sorted(expected)==sorted((r['foe'],r['seed'],r['seat']) for r in sched['schedule'])
    assert meta['parent']==plan['parent']==MODEL and meta['builder']==sha(HERE/'build.py')
    assert read(E/'checks.json')['sha256']==meta['sha256']
    assert read(E/'architecture.json')['script']==sha(HERE/'inspect10.py')
    assert read(E/'failure-cases.json')['script']==sha(HERE/'diagnose.py')
    assert read(E/'failure-cases.json')['games']==sha(E/'games.jsonl.gz')
    build.export()
    assert sha(build.CANDIDATE)==meta['sha256']
    audit.main()
    print('X10 frozen bundle and 40 recorded games verified.')

if __name__=='__main__':verify()

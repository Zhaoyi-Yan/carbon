"""Make the timing-only variant and replay the three affected streams, no new games."""
import sys
from pathlib import Path
import json
import gzip
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from build8 import HERE, sha, once
sys.path.insert(1,str(HERE.parent.parent))
import arena
ORIGINAL='a6b09f5eb7bb646eab0fe43f70881c2151d786003689a76e7e67c8bf6c33d8c3'


def tighten(src,dst):
    assert sha(src)==ORIGINAL
    code=src.read_text()
    code=once(code,'        self._cutoff=start+self.time_budget_ms*0.001','''        # Limit wall time requested by the search itself. Reserve headroom
        # for an uninterruptible CPU operation and the platform call overhead.
        left=float(obs.get('remainingOverageTime',5.))
        if not obs['step']:
            self._x8_pressure=0
        level=getattr(self,'_x8_pressure',0)
        cap=.48 if left<4.99 else (.545 if level else .645)
        self._cutoff=start+min(cap,self.time_budget_ms*.001)''')
    code=once(code,'    res = _AGENT.act(obs, cfg)','''    started8=time.perf_counter()
    res = _AGENT.act(obs, cfg)
    _AGENT._x8_pressure=16 if time.perf_counter()-started8>.79 else max(0,_AGENT._x8_pressure-1)''')
    code=once(code,'            self._check_clock(0.018)',
              '            self._check_clock(.054 if eval_net is self.rollout_net else .095)')
    code=once(code,'if n>6 and (self._small_batch or self._cutoff-time.perf_counter()<0.32):',
              'if n>6 and (n>12 or self._small_batch or self._cutoff-time.perf_counter()<0.38):')
    code=once(code,'    bot._check_clock(.038)','    bot._check_clock(.065)')
    code=once(code,'for k in range(0,len(group),12)])','for k in range(0,len(group),8)])')
    code=once(code,'self._score_worlds_v10(group[k:k+12]', 'self._score_worlds_v10(group[k:k+8]')
    code=once(code,'and deadline-time.perf_counter()>.102 and len(active)<=5:',
              'and deadline-time.perf_counter()>.165 and len(active)<=5:')
    raw=('# X8 timing variant. Separate post-batch timing replay only.\n'+code).encode()
    assert len(raw)<10_000_000
    compile(raw,str(dst),'exec')
    if dst.exists():
        assert dst.read_bytes()==raw
    else:
        dst.write_bytes(raw)


def fixture(task):
    file,strategy,seed,seat=task
    arena.limit_math_threads()
    arena.configure_engine()
    from zerosum_env.envs.carbon import carbon
    with gzip.open(file,'rt') as f:
        row=next(r for r in map(json.loads,f) if r['seed']==seed and r['players'][seat]['name']=='X8')
    assert row['players'][seat]['slow_steps']
    s,e=arena.new_game(seed,300)
    bot=arena.Player(mp.get_context('spawn'),strategy,e.configuration,seed)
    got=[]
    try:
        bot.initialize()
        for j in range(row['players'][seat]['calls']):
            try:
                a=bot.act(arena.observe(s,seat,j,bot.remaining))
            except arena.PolicyFault as exc:
                bot.data['failure']=dict(turn=j,kind=exc.kind,detail=str(exc))
                break
            arena.validate_actions(a,s[0].observation.players[seat])
            got.append(a)
            if j>=row['turns']:
                break
            # The returned action is logged but does not affect any later observation.
            orders,cash=row['actions_and_post_cash'][j]
            for k in (0,1):
                s[k].action=orders[k]
            carbon.compute_next_board(s,e)
            assert [p[0] for p in s[0].observation.players]==cash
    finally:
        bot.close()
    return dict(seed=seed,seat=seat,expected=row['players'][seat]['calls'],timing=bot.data,actions=got)


def main(out):
    original=out/'yan-QQ-X8.py'
    safe=out/'yan-QQ-X8-safe.py'
    tighten(original,safe)
    files=arena.parse_strategies(['batch='+str(original),'timing='+str(safe)])
    log=out/'holdout.jsonl.gz'
    with gzip.open(log,'rt') as f:
        slots=[(row['seed'],k) for row in map(json.loads,f) for k,p in enumerate(row['players'])
               if p['name']=='X8' and p['slow_steps']]
    assert len(slots)==3
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as pool:
        data=list(pool.map(fixture,[(log,f,seed,seat) for seed,seat in slots for f in files]))
    rows=[]
    for a,b in zip(data[::2],data[1::2]):
        n=min(len(a['actions']),len(b['actions']))
        diff=sum(x!=y for x,y in zip(a['actions'],b['actions']))
        rows.append(dict(seed=a['seed'],seat=a['seat'],expected=a['expected'],compared=n,changed=diff,
                         original=a['timing'],variant=b['timing']))
    report=dict(original=sha(original),variant=sha(safe),bytes=safe.stat().st_size,log=sha(log),cases=rows)
    (out/'timing.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Finished both versions on three frozen streams.')


if __name__=='__main__':
    main(Path(sys.argv[1]))

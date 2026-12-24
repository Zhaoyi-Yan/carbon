"""Apply the eight learned FP16 arrays to the frozen public pure-network file.
All executable code and the decoder order remain byte-identical to sketchain's submission.
"""
from core import *
import importlib,time
from collections import Counter
CANDIDATE=R/'yan-QQ-X10.py'
def export():
    pub=make_parent()
    w,line=unpack(pub)
    patch=E/'actor.npz'
    assert read(E/'fit.json')['weights']==sha(patch)
    with np.load(patch) as delta:
        assert set(delta.files)==set(read(E/'fit-plan.json')['keys'])
        for k in delta.files:
            val=delta[k]
            assert w[k].shape==val.shape and w[k].dtype==val.dtype==np.float16 and np.isfinite(val).all()
            w[k]=val
    old=PARENT.read_text()
    pre='# yan-QQ-X10, experimental paired self-play decoder fine-tune.\n# Based on sketchain / v6-ppo-r1-v373-net-10m. Original source: '+UPSTREAM+'\n# Only existing actor parameters changed. Original pure network runtime and action decoder.\n'
    data=pub._v6rt.encode_weights(w,'zlib')
    new_line="_V6_W = "+repr(data)
    assert old.count(line)==1
    updated=pre+old.replace(line,new_line)
    assert updated[len(pre):].replace(new_line,line)==old
    assert len(updated.encode())<10_000_000
    if CANDIDATE.exists():assert updated==CANDIDATE.read_text()
    else:CANDIDATE.write_text(updated)
    start=time.monotonic();m=benchmark.load_strategy('test_x10',CANDIDATE)
    elapsed=time.monotonic()-start
    tbl=m._v6rt.decode_weights(data,'zlib')
    assert set(tbl)==set(w) and all(np.array_equal(tbl[k],v) for k,v in w.items())
    assert [name for name,_ in m._V6_GUARD.tiers]==['placeholder','net']
    meta=dict(source=UPSTREAM,parent=MODEL,sha256=sha(CANDIDATE),bytes=CANDIDATE.stat().st_size,
              patch=sha(patch),builder=sha(Path(__file__)),config=m._v6entry._S['net'].cfg,
              code_equal_except_header_and_weights=True)
    save(E/'delivery.json',meta)
    return pub,m,elapsed

def verify(pub,m,elapsed):
    import rollout as ro
    ro.init()
    benchmark.configure_engine()
    from zerosum_env.envs.carbon import carbon
    n=0; switches=0;changes=0;timings=[];tested=0;max_err=0.;max_delta=0.
    # Masked observations on a pre-existing game, separate from training and arena.
    with gzip.open(GEN/'gx8/evidence/holdout.jsonl.gz') as f:g=json.loads(f.readline())
    s,e=benchmark.new_game(g['seed'],300)
    s2=ro.State.new_game(np.random.RandomState(g['seed']))
    stnet=pub._v6entry._S['net']; gx=m._v6entry._S['net']
    # Cross check the trained group projection against the actual deployment under identical histories.
    import torch,train
    w,_=unpack(pub)
    pp=train.param(w,'mps')
    with np.load(E/'actor.npz') as patch: pc=train.param(patch,'mps')
    fixed=train.Frozen(stnet,ro.nm.gr,'mps')
    dirty=[]; clean=[]; tok=[]; lg=[]; base=[]
    for t,(cmd,cash) in enumerate(g['actions_and_post_cash']):
        obs=benchmark.observe(s,0,t)
        assert not 'full_carbon' in obs
        b=s2.observation(0)
        assert all(obs[k]==b[k] for k in ['players','carbon','trees','step'])
        a=pub.agent(obs,e.configuration)
        begin=time.monotonic(); c=m.agent(obs,e.configuration)
        timings.append(time.monotonic()-begin)
        assert m._V6_GUARD.stats[-1][2]=='net' and not m._V6_GUARD.errors
        benchmark.validate_actions(c,obs.players[0])
        n+=1;switches+=int(a!=c)
        if t%9==0:
            x=pub._v6entry._S['enc']._last
            st=stnet.encode(x)
            fast=ro.net.encode(x,ro.net.fast(ro.nm.planes_of(x)))
            max_err=max(max_err,float(abs(st['X']-fast['X']).max()))
            default,items,features=ro.candidates(st)
            assert default['moves']==ro.net.decode(fast)['moves']
            # Condition on the same earlier worker decisions, never on recorded future actions.
            alt=gx.decode(st,forced=default['moves'])
            for j,(isbase,k,raw) in enumerate(items):
                out=alt['recruit_logits' if isbase else 'logits'][k]
                tok.append(features[j]);base.append(isbase);lg.append(np.pad(raw,(0,2*isbase),constant_values=-1000.))
                dirty.append(np.pad(out-raw,(0,2*isbase)))
                tested+=1
        for i in (0,1):s[i].action=cmd[i]
        carbon.compute_next_board(s,e);s2.advance(cmd)
        assert s2.cash==cash==[p[0] for p in s[0].observation.players]
    raw=dict(tok=np.repeat(np.stack(tok)[:,None],2,1),lg=np.repeat(np.stack(lg)[:,None],2,1),
             idx=np.zeros((tested,7),int),adv=np.zeros((tested,3)))
    raw['idx'][:,3:5]=np.array(base)[:,None]
    d=train.features(raw,stnet,ro.nm.gr,'mps')
    pred=(fixed.forward(pc,d)-fixed.forward(pp,d))[:,0].cpu().numpy()
    max_delta=float(np.max(abs(pred-np.asarray(dirty))))
    assert max_delta<.001 and max_err<.001 and n==299
    return dict(seed=g['seed'],side=0,turns=n,changes=switches,init_sec=elapsed,
            max_sec=max(timings),median_sec=float(np.median(timings)),calls_over_1s=sum(x>1 for x in timings),
            offline_simulator_agreed=n,checked_logits=tested,max_actor_error=max_delta,max_trunk_error=max_err,
            script=sha(Path(__file__)),sha256=sha(CANDIDATE))
if __name__=='__main__':
    pair=export()
    if '--check' in sys.argv and not (E/'checks.json').exists():save(E/'checks.json',verify(*pair))
    print('Single-file network verified')

"""Inspect candidates on the frozen G14 opening. No code from the opponent is redistributed."""
from opening import *
from types import SimpleNamespace,MethodType
from copy import deepcopy
import inspect,textwrap

def fixed(module,st,env,s):
    prefix=origin()['actions_and_post_cash']
    for t,(moves,cash) in enumerate(prefix[:9]):
        module.agent(benchmark.observe(st,s,t),env.configuration)
        assert advance(st,env,moves)==cash
    return benchmark.observe(st,s,9)

def menu(bases,a):
    return [a.get(b) for b in bases]

def ours(task):
    label,path,s=task
    assert digest(path)==HASH[label]
    code=path.read_text()
    target='    m=len(replies)\n    plans=[anchor]'
    assert code.count(target)==1
    code=code.replace(target,"    global capture\n"+target)
    target='    states=[_step(board,side,a,b,cfg) for a in plans for b in replies]'
    assert code.count(target)==1
    code=code.replace(target,'    capture=plans\n'+target)
    # Record every surviving menu in the G4 refinement, including the original action.
    for needle,obs in [
        ('    score=first[keep]',"    global retained,ending\n    retained=[list(keep)]\n"),
        ('        keep=[keep[j] for j in indices]',"        retained.append([keep[j] for j in indices])\n"),
        ('    if score[j]>threshold and j:',"    ending=(list(map(float,score)),float(threshold))\n")]:
        assert code.count(needle)==1
        code=code.replace(needle,obs+needle)
    mod=benchmark.load_strategy('our_probe',path,source=code.encode())
    mod._CLOCK=lambda:0.
    st,env=benchmark.new_game(PROBE,300)
    ob=fixed(mod,st,env,s)
    a=mod.agent(ob,env.configuration)
    options=mod.capture
    b=ob.players[s][1]
    n=[menu(b,x).count('RECPLANTER') for x in options]
    return dict(name=label,seat=s,n=len(n),two=n.count(2),one=n.count(1),zero=n.count(0),
                anchor=menu(b,options[0]),selection=menu(b,a),hires=[menu(b,x) for x in options],
                survivors=mod.retained,scores=mod.ending[0],threshold=mod.ending[1])

def theirs(task):
    label,path,s=task
    assert digest(path)==HASH[label]
    mod=benchmark.load_strategy('opponent_probe',path,source=path.read_bytes())
    mod.time=SimpleNamespace(perf_counter=lambda:0.)
    mod._TRAIN_LOG=True
    st,env=benchmark.new_game(PROBE,300)
    ob=fixed(mod,st,env,s)
    agent=mod._AGENT
    cls=type(agent)
    src=textwrap.dedent(inspect.getsource(cls._score_worlds_v10))
    first=src.index('        if (n_mw == 0')
    last=src.index('        rem_lf',first)
    ns={}
    exec(src[:first]+src[last:],vars(mod),ns)
    variants={}
    for variant in ('full','no_reserve_penalty','no_rescue','no_zero_income_guard','no_rank_bonus','no_economy','no_guard_or_economy'):
        obj=deepcopy(agent)
        mod._AGENT=obj
        before=mod._WEIGHTS
        if variant=='no_rank_bonus':mod._WEIGHTS=[]
        if variant=='no_reserve_penalty':
            raw=textwrap.dedent(inspect.getsource(cls._econ_delta))
            key='if a!=self._apply_tree_continuity(st,pid,a):v-=.070'
            assert raw.count(key)==1
            exec(raw.replace(key,'pass'),vars(mod),ns)
            obj._econ_delta=MethodType(ns['_econ_delta'],obj)
        if variant in ('no_economy','no_guard_or_economy'):obj._econ_delta=lambda *args:0.
        if variant=='no_rescue':obj._rescue=lambda *args:cls._rescue(obj,*args[:-1],lambda x:None)
        if variant in ('no_zero_income_guard','no_guard_or_economy'):
            obj._score_worlds_v10=MethodType(ns['_score_worlds_v10'],obj)
        chosen=mod.agent(ob,env.configuration)
        mod._WEIGHTS=before
        info=obj.last_stats
        feats,dist,options,winning=info['train']
        b=ob.players[s][1]
        choices=[menu(b,x) for x in options]
        n=[x.count('RECPLANTER') for x in choices]
        variants[variant]=dict(n=len(n),two=n.count(2),one=n.count(1),zero=n.count(0),
            selection=menu(b,chosen),choice=chosen,prior=choices[0],depth=info['d_reached'],
            retained=info['columns'],judged=info['sec_done']+1,pre=menu(b,info['pre']))
    return dict(name=label,seat=s,variants=variants)

if __name__=='__main__':
    out,g4,x2,opp=map(Path,sys.argv[1:5])
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(ours,[(k,f,s) for k,f in [('G4',g4),('X2',x2)] for s in (0,1)]))
        rows.extend(pool.map(theirs,[('Tingchao',opp,s) for s in (0,1)]))
    if '--verify' in sys.argv:assert rows==read(out/'trace.json')
    else:write(out/'trace.json',rows)
    for z in rows:
        if 'variants' not in z:print(z)
        else:print(z['seat'],[(k,x['two'],x['one'],x['selection']) for k,x in z['variants'].items()])

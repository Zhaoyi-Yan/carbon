"""Deterministic G9 build. No new weights, downloads or dependencies."""
from common9 import *


def build(baseline,out,mode):
    frozen(baseline)
    assert mode in MODES[1:] and baseline.resolve()!=out.resolve()
    src=baseline.read_text()
    code=(HERE9/'logic.py').read_text()
    def patch(old,new):
        nonlocal src
        assert src.count(old)==1,(old,src.count(old))
        src=src.replace(old,new)
    patch('def _g4_weights(obs):',code+'\n\n_G9_C,_G9_T,_G9_M,_G9_E='+repr(flags(mode))+'\n\ndef _g4_weights(obs):')
    # Proposal stage. Touch only the actual player's width-14 beams.
    patch('    return [(dict(key), score) for key, score in plans.items()]',
          '''    options=[(dict(key), score) for key,score in plans.items()]
    return _g9_portfolio(board,side,mv,hazard,options,width,left)''')
    patch('    global _TRACKER,_HIST\n    start=_CLOCK()', '''    global _TRACKER,_HIST,_G9_SIDE
    start=_CLOCK()
    _G9_SIDE=int(observation['player'])''')
    patch('    anchor=_choose(observation,','''    left=cfg.get('episodeSteps',300)-1-observation['step']
    _g9_prepare(SimState.from_obs(observation,belief),side,left)
    anchor=_choose(observation,''')
    patch('        return anchor\n    return _g4_refine(observation,opp,belief,known,logits,np.stack([x,y]),cfg,start,anchor,weights)',
          '''        return _g9_finish(observation,belief,anchor,left)
    chosen=_g4_refine(observation,opp,belief,known,logits,np.stack([x,y]),cfg,start,anchor,weights)
    return _g9_finish(observation,belief,chosen,left)''')
    # A shared pursuit hypothesis is evaluated against every friendly plan.
    patch('    replies,weights=_g4_replies(board,1-side,', '''    if _G9_T and _G9_HUNT[1-side]:
        intercept=_g9_pressure(board,1-side,predicted)
        if intercept is not None:
            backup=intercept
    replies,weights=_g4_replies(board,1-side,''')
    patch('    m=len(replies)\n    plans=[anchor]', '''    if _G9_T and _G9_HUNT[1-side] and len(replies)==1:
        replies.append(replies[0])
        weights=np.array([.82,.18])
    m=len(replies)
    plans=[anchor]''')
    patch('def _g4_future(states,known,cfg,side,depth):','def _g4_future(states,known,cfg,side,depth,replies,backup):')
    patch('    return values,actions\n','''    if _G9_T and depth<=5:
        m=len(replies)
        for j,state in enumerate(states):
            stress=(j%m==m-1 if replies[0]==replies[-1] else replies[j%m]==backup)
            _g9_continue(state,side,actions,2*j,depth,stress)
    return values,actions
''')
    patch('values,actions=_g4_future(states,known,cfg,side,depth)','values,actions=_g4_future(states,known,cfg,side,depth,replies,backup)')
    # Restrict joint arrivals to the last two actions at own bases.
    patch('def _valid(board, side, order):','''def _valid(board, side, order):
    if _G9_M and board.step>=297:
        return _g9_valid(board,side,order)''')
    patch('    reserved = set()\n\n    for _, _, cargo, _, wid, pos, kind, is_deadline in workers_list:',
          '''    reserved = set()
    stacking = _G9_M and remaining<=2
    loaded_bases=set()

    for _, _, cargo, _, wid, pos, kind, is_deadline in workers_list:''')
    patch('            if nxt not in reserved:', '''            if nxt not in reserved or (stacking and is_col and cargo>0 and nxt in loaded_bases):''')
    patch('        reserved.add(chosen_nxt)','''        if stacking and is_col and cargo>0 and chosen_nxt in my_bases:
            loaded_bases.add(chosen_nxt)
        reserved.add(chosen_nxt)''')
    patch('            s = float(mv_logits[a, pos])','''            s = float(mv_logits[a, pos])
            if stacking and is_col and cargo>0 and nxt in my_bases:
                s+=42. if remaining==1 else 2.''')
    patch('    plans = {}\n    for pressure in (0, 1):','''    # Descending cargo order places every positive collector before all
    # empty workers/planters. Only that leading group can share a base bit.
    shared={1<<p for p in bases} if _G9_M and left<=2 else set()
    plans = {}
    for pressure in (0, 1):''')
    patch('            nxt = []\n            for rank, prior, cells, order, cash, count in beam:',
          '''            can_stack=bool(shared) and workers[uid][1]>0 and workers[uid][2]=='COLLECTOR'
            nxt = []
            for rank, prior, cells, order, cash, count in beam:''')
    patch('                    if cells & bit or price > cash or (price and count >= cfg.get("workerLimit", 10)):',
          '''                    if cells & bit:
                        if not can_stack or bit not in shared:
                            continue
                        _G4_TRACE['shared']+=1
                    if price > cash or (price and count >= cfg.get("workerLimit", 10)):''')
    patch('            if col and load > 0 and hazard[q] <= load:',
          '''            if _G9_M and left<=2 and col and load>0 and q in bases:
                score+=35. if left==1 else 1.8
            elif col and load > 0 and hazard[q] <= load:''')
    # Economic projection for both players, including simulated continuations.
    patch('        k = len(owners)\n        t_eff =', '''        k = len(owners)
        if _G9_E and k>1 and any(t!=owners[0][1] for _,t in owners):
            _g9_reserve(carb,owners,cell_abs,reserve)
            continue
        t_eff =''')
    patch('                    if dh <= remaining - 1:', '''                    if _G9_E:
                        bank_cargo[p]+=_g9_bank(pos,cg,dh,bs,rmap,remaining)
                        if dh>1 and rmap.get(pos,_INF)<=cg:
                            threat_cargo[p]+=.35*cg
                    elif dh <= remaining - 1:''')
    raw=('# Genesis G9. Joint route proposals, pursuit, depot sharing and cash projection.\n'+src).encode()
    assert len(raw)<10_000_000,len(raw)
    compile(raw,'Genesis-G9.py','exec')
    out.write_bytes(raw)
    return dict(bytes=len(raw),sha256=digest(out))


if __name__=='__main__':
    baseline,out=map(Path,sys.argv[1:])
    out.mkdir(parents=True,exist_ok=True)
    variants={m:build(baseline,out/name(m),m) for m in MODES[1:]}
    write(out/'variants.json',variants)
    print(variants['combined'])

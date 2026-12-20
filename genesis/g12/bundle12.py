"""Build the open-only test or the final single-file policy from frozen G6."""
from common12 import *


def build(base,dest,opening=False,transport=True):
    frozen(base)
    assert base.resolve()!=dest.resolve()
    src=base.read_text()
    def patch(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    def read(name):
        return (HERE12/(name+'.py')).read_text()+'\n'
    if opening:
        patch('def _state_values(boards, side, cfg, start):',read('liquidity')+
              'def _state_values(boards, side, cfg, start):')
        patch('    return (sign*(cash+residual)).tolist()', '''    scores=sign*(cash+residual)
    if boards[0].step<100:
        scores+=_expand12(boards,side)
    return scores.tolist()''')
        patch('    values=_g4_score(states,side,cfg,nnval,_G4_COEF)', '''    values=_g4_score(states,side,cfg,nnval,_G4_COEF)
    if states[0].step<100:
        values+=_expand12(states,side)''')
    if transport:
        src=transport_source(src)
    data=('# Genesis G12. Frozen G6 weights. Transport=%s, opening=%s.\n'%(transport,opening)+src).encode()
    assert len(data)<10_000_000
    compile(data,str(dest),'exec')
    dest.write_bytes(data)
    return dict(bytes=len(data),sha256=digest(dest),opening=opening,transport=transport)


def transport_source(src):
    def edit(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    edit('def _g4_weights(obs):',ROUTES.read_text()+'\n'+(HERE12/'counter.py').read_text()+'\n\ndef _g4_weights(obs):')
    edit('    replies,weights=_g4_replies(board,1-side,','''    w,offers=None,[]
    hostile=None
    old=_resume12(board,side)
    if left>=4 and _CLOCK()-start<.535:
        w,offers=_route_set12(board,side,anchor,old)
        if offers:
            counter=_hunt12(board,side,w,predicted)
            if counter:
                hostile,n_units=counter
                backup=hostile
                _G4_TRACE['pursuit']+=1
                _G4_TRACE['double_gate']+=int(n_units==2)
    replies,weights=_g4_replies(board,1-side,''')
    edit('    replies,weights=_g4_replies(board,1-side,[predicted,worlds[0],backup],weights)', '''    prior_weights=weights
    replies,weights=_g4_replies(board,1-side,[predicted,worlds[0],backup],weights)
    if hostile is not None:
        # Even identical first moves can lead to distinct pursuit policies.
        replies=[predicted,worlds[0],hostile]
        weights=prior_weights
        if predicted==worlds[0]:
            replies=[predicted,hostile]
            weights=np.array([prior_weights[0]+prior_weights[1],prior_weights[2]])''')
    a=src.index('    plans=[anchor]',src.index('def _g4_refine('))
    z=src.index('    if len(plans)==1:',a)
    edit(src[a:z],'''    plans,lp,roles=_pool12(board,side,anchor,options,offers)
''')
    edit('    states=[states[j*m+k] for j in keep for k in range(m)]','''    if roles:
        # Compare each route through the intervening moves, without losing
        # the incumbent or the two strongest regular alternatives.
        native=[j for j in order if j not in roles]
        keep=native[:max(3,len(keep)-len(roles))]+list(roles)
    missions=[roles.get(j) for j in keep for k in range(m)]
    states=[states[j*m+k] for j in keep for k in range(m)]''')
    edit('        score=_g4_combine(values,weights)','''        if roles:
            _push12(states,side,actions,missions,replies,hostile,w,depth)
        score=_g4_combine(values,weights)''')
    edit('        slots=[j*m+k for j in indices for k in range(m)]','''        if roles and depth<=2:
            native=[i for i,x in enumerate(keep) if x not in roles]
            main=sorted(native[1:],key=lambda j:-score[j]-10*lp[keep[j]])
            indices=[0]+main[:2]+[j for j,x in enumerate(keep) if x in roles]
        slots=[j*m+k for j in indices for k in range(m)]
        if roles:missions=[missions[h] for h in slots]''')
    edit('            score.append(.54*mid+.34*final[j]+.12*first[i]+11*lp[i])','''            if roles and depth>=6:
                score.append(.40*mid+.50*final[j]+.10*first[i]+11*lp[i])
            else:
                score.append(.54*mid+.34*final[j]+.12*first[i]+11*lp[i])''')
    edit('        return plans[keep[j]]','        return _commit12(board,side,plans[keep[j]],roles.get(keep[j]))')
    edit('    global _TRACKER,_HIST\n    start=_CLOCK()', '''    global _TRACKER,_HIST,_G12_NEXT
    start=_CLOCK()
    if observation['step']==0:
        _G12_NEXT=None''')
    assert all(src.count('def '+name+'(')==1 for name in (
        '_g4_weights','_g4_replies','_g4_future','_g4_refine','_push12','_pool12','_commit12','agent'))
    return src


if __name__=='__main__':
    folder=Path(sys.argv[2])
    print(build(Path(sys.argv[1]),folder/'Genesis-G12.py',
          json.loads((folder/'opening.json').read_bytes())['adopt']))

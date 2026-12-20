"""Small, assertion-checked source transformation of the frozen G6 single file."""
from common11 import *


def build(base,dest):
    frozen(base)
    assert base.resolve()!=dest.resolve()
    src=base.read_text()
    def patch(old,new):
        nonlocal src
        assert src.count(old)==1,old
        src=src.replace(old,new)
    patch('def _g4_weights(obs):',(HERE11/'tasks.py').read_text()+'\n\ndef _g4_weights(obs):')
    patch('def _g4_future(states,known,cfg,side,depth):',
          'def _g4_future(states,known,cfg,side,depth,keep,assignments,replies,traps,hostile):')
    patch('    actions=[decode_actions(view,mv[j],rc[j],cfg) for j,view in enumerate(views)]',
          '''    if depth<=4:
        count=len(replies)
        for row,b in enumerate(states):
            i,h=divmod(row,count)
            _bias11(b,side,mv[2*row+side],assignments[keep[i]],depth)
            if traps and replies[h]==hostile:
                _bias11(b,1-side,mv[2*row+1-side],traps,depth)
    if depth>=3:
        for row,b in enumerate(states):
            values[row]+=_fragile11(b,1-side)-_fragile11(b,side)
    actions=[decode_actions(view,mv[j],rc[j],cfg) for j,view in enumerate(views)]''')
    patch('    replies,weights=_g4_replies(board,1-side,', '''    enabled=board.step>=18 and left>=4 and _CLOCK()-start<.535
    memo=_recall11(board,side)
    traps={}
    if enabled:
        backup,traps=_response11(board,1-side,emv,cfg,predicted,backup)
    replies,weights=_g4_replies(board,1-side,''')
    begin=src.index('    plans=[anchor]')
    block=src[begin:src.index('    if len(plans)==1:',begin)]
    prior='\n'.join('    '+a for a in block.splitlines())
    patch(block,'''    if enabled:
        menu=_offers11(board,side,blend_mv,cfg,memo)
        plans,lp,assignments,special=_portfolio11(board,side,menu,anchor,options,memo)
    else:
'''+prior+'''
        assignments=[{} for a in plans]
        special=set()
''')
    patch('    keep=order[:min(len(order),max(5,14//m))]',
          '''    first_cap=min(len(order),max(5,14//m))
    keep=_protect11(order,first_cap,range(len(plans)),special,first+10*np.asarray(lp))''')
    patch('values,actions=_g4_future(states,known,cfg,side,depth)',
          'values,actions=_g4_future(states,known,cfg,side,depth,keep,assignments,replies,traps,backup)')
    patch('        indices=[0]+sorted(range(1,len(keep)),key=lambda j:-score[j]-10*lp[keep[j]])[:cap-1]',
          '''        rank=[0]+sorted(range(1,len(keep)),key=lambda j:-score[j]-10*lp[keep[j]])
        if depth<3:
            indices=_protect11(rank,cap,keep,special,score+10*np.asarray(lp)[keep])
        else:
            indices=rank[:cap]''')
    patch('        return plans[keep[j]]\n    return anchor',
          '''        key=keep[j]
        _G4_TRACE['switched']+=int(key in special)
        return _remember11(board,side,plans[key],assignments[key],memo)
    return _remember11(board,side,anchor,assignments[0],memo)''')
    patch('    global _TRACKER,_HIST\n    start=_CLOCK()', '''    global _TRACKER,_HIST,_G11_MEM
    start=_CLOCK()
    if observation['step']==0:
        _G11_MEM=None''')
    patch('        return anchor\n    return _g4_refine(observation,opp,belief,known,logits,np.stack([x,y]),cfg,start,anchor,weights)',
          '''        return _finish11(observation,anchor)
    chosen=_g4_refine(observation,opp,belief,known,logits,np.stack([x,y]),cfg,start,anchor,weights)
    return _finish11(observation,chosen)''')
    source=('# Genesis G11. Joint tasks, short commitments and contested lanes on the frozen G6 search.\n'+src).encode()
    assert len(source)<10_000_000,len(source)
    compile(source,str(dest),'exec')
    dest.write_bytes(source)
    return dict(bytes=len(source),sha256=digest(dest))


if __name__=='__main__':
    print(build(*map(Path,sys.argv[1:])))

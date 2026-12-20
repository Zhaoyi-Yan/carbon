"""Reproducible G13 overlay, preserving the frozen G12 model payload."""
from common13 import *


def build(base,dst,arm='joint',shield_only=False,guarded=False):
    assert digest(base)==V12 and base.resolve()!=dst.resolve()
    assert not shield_only or arm in DEF
    src=base.read_text()
    def patch(x,y):
        nonlocal src
        assert src.count(x)==1,x
        src=src.replace(x,y)
    extra=(HERE13/'shield.py').read_text()
    if not shield_only:extra+='\n'+(HERE13/'attack.py').read_text()
    patch('def _g4_weights(obs):',f'_G13_FLAGS={OPTIONS[arm]}\n'+extra+'\n\ndef _g4_weights(obs):')
    patch('    gmv,grc,_=_G4.forward_batch(planes)','''    global _G13_PRED
    _G13_PRED=predicted
    gmv,grc,_=_G4.forward_batch(planes)''')
    patch('    return _g4_refine(observation,opp,belief,known,logits,np.stack([x,y]),cfg,start,anchor,weights)',
          '''    global _G13_PRED
    _G13_PRED=None
    order=_g4_refine(observation,opp,belief,known,logits,np.stack([x,y]),cfg,start,anchor,weights)
    if _G13_PRED is None:return order
    return _apply13(SimState.from_obs(observation,belief),side,order,_G13_PRED)''')
    if guarded:
        assert not shield_only
        patch('def _g4_weights(obs):',(HERE13/'veto.py').read_text()+'\n\ndef _g4_weights(obs):')
        patch('    if _G13_FLAGS&8 and not info[-1]:cmd=_raid13(b,s,cmd,info,pred)',"""    if _G13_FLAGS&8 and not info[-1]:
        raid=_raid13(b,s,cmd,info,pred)
        if raid!=cmd:
            if _worth13(b,s,cmd,raid,pred):cmd=raid
            else:_G4_TRACE['vetoed']+=1""")
        patch('    if _G13_PRED is None:return order',"""    if _G13_PRED is None:return order
    global _G13_ROLL
    _G13_ROLL=start,known,cfg,opp,logits[2],logits[3]""")
    data=('# Genesis G13. Depot pressure and recovery on frozen G12.\n'+src).encode()
    compile(data,str(dst),'exec')
    assert len(data)<10_000_000,len(data)
    dst.write_bytes(data)
    return dict(sha256=digest(dst),bytes=len(data),arm=arm,base=V12)


if __name__=='__main__':
    print(build(Path(sys.argv[1]),Path(sys.argv[2]),guarded='--guarded' in sys.argv))

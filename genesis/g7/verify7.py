"""Check the delivery against archived weights and test memory isolation without playing games."""
from common7 import *
import base64
import re
import tempfile
import numpy as np
import bundle7


def verify(out,baseline):
    record=json.loads((out/'schedule.json').read_bytes())
    assert record['baseline']==G6 and record['tag']==TAG and record['revision']==REV
    with tempfile.TemporaryDirectory() as staging:
        path=Path(staging)/'Genesis-G7.py'
        bundle7.build(out,baseline,path)
        assert path.stat().st_size==record['candidate']['bytes']<10_000_000
        assert digest(path)==record['candidate']['sha256']
        code=path.read_bytes()
        policy=benchmark.load_strategy('checked_g7',path,source=code)

    def payloads(src):
        chunks=re.findall(rb'(?ms)^(_W_B85(?:_\w+)? = """)(.*?)"""',src)
        return {k:b''.join(v.split()) for k,v in chunks}
    original=payloads(baseline.read_bytes())
    assert len(original)==4 and payloads(code)==original
    assert base64.b85encode((PRIOR/'network.xz').read_bytes()) in code
    with np.load(out/'gru.npz') as model:
        frozen_params=[v.astype('f') for v in model.values()]
    assert len(frozen_params)==len(policy._G7PARAM)
    step=policy._G7STEP
    assert np.array_equal(step[:,1:],policy.NB4)
    assert np.array_equal(policy._G7D,policy.RING_DIST)
    a=[100,{'a':113,'b':200},{'x':[10,80,'COLLECTOR']},{}]
    b=[90,{'c':20,'d':100},{'y':[11,0,'COLLECTOR'],'z':[71,0,'PLANTER']},{}]
    ob=dict(player=0,step=0,players=[a,b])
    carbon=np.full(225,9.)
    known=np.ones(225)
    def root():
        scores=np.zeros((5,225),np.float32)
        policy._g7_root(ob,carbon,known,[None,None,scores,None])
        return scores
    first=root()
    parent=policy._G7MEM
    h0=parent.h.copy()
    before=parent.prev
    view=dict(player=1,step=1,players=[a,[90,b[1],{'z':[86,0,'PLANTER'],
              'new':[20,0,'COLLECTOR'],'y':[12,0,'COLLECTOR']},{}]],carbon=carbon)
    def branch():
        return policy._g7_fork(parent,view,known,np.zeros_like(first))
    child,probs=branch()
    assert child.key==(1,1) and parent.key==(1,0)
    assert parent.prev is before and 'new' not in before and 'new' in child.prev
    assert np.array_equal(h0,parent.h) and not np.shares_memory(parent.h,child.h)
    assert all(np.isclose(p.sum(),1) for p in probs.values())
    child.h.fill(100)
    assert np.array_equal(parent.h,h0) and np.array_equal(branch()[0].h,branch()[0].h)
    _,_,links=parent.features(view['players'],1,1,carbon,known,np.zeros((3,5),'f'))
    assert links[:3].tolist()==[1,11,0] and links[10]==10
    assert np.array_equal(first,root()) and np.array_equal(h0,parent.h)
    ob['step']=9
    root()
    assert all(row[4]==0 for row in parent.prev.values())
    board=policy.SimState.from_obs(ob,carbon)
    action=policy._g7_counter(board,0,{},{},{'y':np.full(5,.2),'z':np.full(5,.2)})
    assert action=={'y':'LEFT'} and policy._valid(board,1,action)
    assert all(np.array_equal(x,y) for x,y in zip(frozen_params,policy._G7PARAM))
    print('Verified exact rebuild, inherited parameters, geometry, UID links, new game reset, '
          'isolated branches, legal interception and immutable GRU weights.')


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))

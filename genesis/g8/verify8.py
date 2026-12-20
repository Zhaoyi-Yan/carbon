"""Deterministic rebuilding and focused checks on the exact in-file implementation."""
import tempfile
from common8 import *
from bundle8 import build
import numpy as np


def verify(folder,previous):
    schedule=json.loads((folder/'schedule.json').read_text())
    assert schedule['baseline']==G6 and schedule['revision']==REV and schedule['parent']==G7
    assert schedule['variants']==json.loads((folder/'variants.json').read_text())
    report=json.loads((folder/'training.json').read_text())
    assert digest(ARCH/'manifest.json')==report['manifest']
    assert schedule['candidate']==schedule['variants']['both']
    assert json.loads((folder/'memory.json').read_text())['sha256']==schedule['candidate']['sha256']
    with tempfile.TemporaryDirectory() as td:
        def load_ablations():
            for mode in MODES[1:]:
                file=Path(td)/f'{mode}.py'
                assert build(folder,previous,file,mode)==schedule['variants'][mode]
                yield file.read_bytes()
        risk,routes,src=load_ablations()
        assert risk==src.replace(b'_G8_ROUTES=True',b'_G8_ROUTES=False')
        assert routes==src.replace(b'_G8_RISK=True',b'_G8_RISK=False')
        v=benchmark.load_strategy('g8_verify',Path(td)/'both.py',source=src)
    with np.load(folder/'risk.npz') as z:
        assert all(np.array_equal(a,b) for a,b in zip(z.values(),v._G8PARAM))
    with np.load(ARCH/'gru.npz') as z:
        assert all(np.array_equal(a,b) for a,b in zip(z.values(),v._G7PARAM))
    # Toroidal contact: the empty enemy at column 13 can step right to
    # intercept a full worker moving left from column 0 to column 14.
    team=[100,{'a':42,'b':80},{'w':[0,300,'COLLECTOR']},{}]
    enemy=[100,{'c':30,'d':170},{'u':[13,0,'COLLECTOR']},{}]
    prob={'u':np.asarray([.987,.003,.004,.004,.002])}
    cases=list(v._g8_cases([team,enemy],0,100,prob,prob,v._G7STEP,v._G7D))
    assert len(cases)==1 and cases[0][1:3]==(4,14)
    w,a,q,b,paths,f=cases[0]
    v._G8_CASES={(w,a):(q,b,paths,.004)}
    board=v.SimState.from_obs(dict(step=100,players=[team,enemy]),np.zeros(225))
    plans=[{'w':'LEFT'},{'w':'RIGHT'}]
    replies=[{}]
    weights=v._g8_reply(board,0,plans,np.ones(1),replies,np.zeros((5,225)),[0.,0.])
    assert replies==[{}, {'u':'RIGHT'}] and v._valid(board,1,replies[1])
    assert np.isclose(weights.sum(),1) and v._G4_TRACE['tail']==1
    assert np.all(v._g8_adjust(plans,weights,replies)==0)
    assert v._g8_adjust(plans,[1.],[{}])[1]>0
    enemy[2]['u'][1]=301
    assert not list(v._g8_cases([team,enemy],0,100,prob,prob,v._G7STEP,v._G7D))
    enemy[2]['u'][1]=300
    assert list(v._g8_cases([team,enemy],0,100,prob,prob,v._G7STEP,v._G7D))
    # A two-step approach from tile 4 can cut across the lane 0 -> 1 -> 2.
    team[1]={'a':6,'b':80}
    enemy[2]['u']=[4,0,'COLLECTOR']
    board=v.SimState.from_obs(dict(step=100,players=[team,enemy]),np.zeros(225))
    v._G7LIKES=prob
    replies=[{}]
    weights=v._g8_cutoff(board,0,plans,replies,np.ones(1))
    assert weights is not None and np.isclose(weights.sum(),1)
    assert replies==[{}, {'u':'LEFT'}] and v._valid(board,1,replies[1])
    print('Rebuilt all three files. Verified controls, weights, wrap-around, ties, rare responses, coverage and two-step cutoffs.')


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))

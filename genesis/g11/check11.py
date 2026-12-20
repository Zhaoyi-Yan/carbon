"""No-match tests. Real simulator settlement, assignments, threats and memory boundaries."""
from common11 import *
from bundle11 import build
from tempfile import TemporaryDirectory
from copy import deepcopy
from zerosum_env.envs.carbon import carbon


def tests(v):
    col='COLLECTOR'
    cfg=v.DEFAULT_CFG
    obs=dict(player=0,step=120,carbon=[30.]*225,trees={},players=[
        [100,{'home':64},{'a':[61,173.,col],'b':[78,0.,col],'p':[75,0.,'PLANTER'],'e':[41,0.,col]},{}],
        [100,{'away':38},{'r':[42,186.,col],'m':[76,30.,col]},{}]])
    board=v.SimState.from_obs(obs)
    mv=np.zeros((5,225))
    offers=v._offers11(board,0,mv,cfg,{})
    roles=set()
    valid=0
    for mode in range(4):
        for _,_,_,_,actions,tasks in v._assign11(board,0,offers,{},mode):
            assert v._valid(board,0,actions)
            assert all(v._dest11(board,0,w,actions)!=38 for w in board.workers[0])
            tokens=set()
            for w,(role,goal,who) in tasks.items():
                roles.add(role)
                token=(1,goal,v.RING_DIST[board.workers[0][w][0]][goal]) if role==1 else (
                      (role,who) if role>=4 else (0,goal))
                assert token not in tokens
                tokens.add(token)
            valid+=1
    assert valid and {1,2,3,5}<=roles,roles
    # Test guard assignment separately, next to a contested return lane.
    all_bids={bid[0][0] for bids in offers.values() for _,_,_,a in bids for bid in a}
    assert 4 in all_bids,all_bids
    # Memory follows the actual selected action; stale positions and death must invalidate it.
    goal=(1,64,None)
    cmd={'a':'RIGHT'}
    v._remember11(board,0,cmd,{'a':goal},{})
    mem=deepcopy(v._G11_MEM)
    nxt=v.step_state(board,cmd,{},cfg)
    assert v._recall11(nxt,0)['a']==(goal,123)
    for side,change in ((1,'side'),(0,'position'),(0,'death'),(0,'skip'),(0,'restart'),(0,'paid')):
        v._G11_MEM=deepcopy(mem)
        state=nxt.copy()
        if change=='position':state.workers[0]['a'][0]=47
        if change=='death':del state.workers[0]['a']
        if change=='skip':state.step+=1
        if change=='restart':state.step=0
        if change=='paid':state.workers[0]['a'][1]=0
        assert not v._recall11(state,side)
    # An immediate lighter interceptor suppresses the directional bonus.
    nxt.workers[1]['m'][0]=48
    logits=mv.copy()
    v._bias11(nxt,0,logits,{'a':goal},1)
    assert logits[2,62]==0.
    del nxt.workers[1]['m']
    v._bias11(nxt,0,logits,{'a':goal},1)
    assert logits[2,62]>0.
    assert v._protect11([0,1,2,3],3,range(4),{3},[0.,1.,0.,-35.])==[0,1,3]
    assert v._protect11([0,1,2,3],3,range(4),{3},[0.,1.,0.,-85.])==[0,1,2]
    # Tie and non-tie simultaneous arrivals pay the full sum, in both seats.
    payout=[]
    for side in (0,1):
        for loads in ((94.,94.),(115.,58.),(78.,82.,111.)):
            st,env=benchmark.new_game(73002478,300)
            raw=st[0].observation
            raw.step=298
            raw.full_carbon=[0.]*225
            workers={f'player-{side}-worker-{i}':[p,b,col] for i,(p,b) in enumerate(zip((63,49,65),loads))}
            raw.players[side][1]={f'player-{side}-recrtCenter-0':64}
            raw.players[side][2]=workers
            raw.players[1-side][1]={f'player-{1-side}-recrtCenter-0':188}
            raw.players[1-side][2]={}
            first={next(iter(workers)):'RIGHT'}
            assert v._finish11(benchmark.observe(st,side,297),first)==first
            final=v._finish11(benchmark.observe(st,side,298),first)
            assert len(final)==len(loads)
            benchmark.validate_actions(final,raw.players[side])
            st[side].action=final
            carbon.compute_next_board(st,env)
            paid=st[0].observation.players[side][0]-80
            assert paid==sum(loads)
            payout.append(paid)
    return dict(valid_plans=valid,roles=sorted(all_bids),payouts=payout,
                cancellation_cases=6,threat=True,protected=True)


def run(folder,base):
    with TemporaryDirectory() as d:
        dst=Path(d)/'G11.py'
        meta=build(base,dst)
        assert meta==json.loads((folder/'schedule.json').read_bytes())['candidate']
        v=benchmark.load_strategy('check11',dst,source=dst.read_bytes())
        return dict(**meta,**tests(v))


if __name__=='__main__':
    out,base=map(Path,sys.argv[1:3])
    record=run(out,base)
    if '--verify' in sys.argv:
        assert record==json.loads((out/'checks.json').read_bytes())
    else:
        write(out/'checks.json',record)
    print(record)

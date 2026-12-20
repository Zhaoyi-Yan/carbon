"""Check settlement in both engines, exact reachability, and the archived G6 loss."""
from copy import deepcopy
import gzip
import tempfile
import numpy as np
from common9 import *
from bundle9 import build
from forks9 import advance

W='player-1-worker-27'
SOURCE='b0e32145e1bdb7c66208c04425b260ba-1.json.gz'


def synthetic(v,base):
    mv=np.zeros((5,225))
    rc=np.zeros((3,225))
    checked=[]
    for seat in (0,1):
        for loads in ((120.,65.),(90.,90.),(38.,80.,120.)):
            for t in (296,297,298):
                st,env=benchmark.new_game(1674245,300)
                cfg=env.configuration
                obs=st[0].observation
                obs.step=t
                obs.full_carbon=[0.]*225
                cells=[63,49,65]
                orders={}
                obs.players[seat][1]={f'player-{seat}-recrtCenter-0':64}
                obs.players[1-seat][1]={f'player-{1-seat}-recrtCenter-0':187}
                workers={}
                for i,amount in enumerate(loads):
                    w=f'player-{seat}-worker-{i}'
                    workers[w]=[cells[i],amount,'COLLECTOR']
                    orders[w]=('RIGHT','DOWN','LEFT')[i]
                obs.players[seat][2]=workers
                obs.players[1-seat][2]={}
                view=benchmark.observe(st,seat,t)
                b=v.SimState.from_obs(view,obs.full_carbon)
                assert not base._valid(b,seat,orders)
                assert v._valid(b,seat,orders)==(t>=297)
                plans=v._plans(b,seat,mv,rc,{},cfg,14)
                assert any(cmd==orders for cmd,_ in plans)==(t>=297)
                assert (v.decode_actions(view,mv,rc,cfg)==orders)==(t>=297)
                if t<297:
                    continue
                if t==298:
                    assert v._g9_finish(view,b.carbon,{},1)==orders
                    assert base.exact_economy_components(b,seat,cfg)[2]==0
                    assert abs(v.exact_economy_components(b,seat,cfg)[2]-sum(loads)*.995)<1e-6
                # No sharing on unowned squares or with a hire, empty worker or planter.
                for home in (192,187):
                    other=b.copy()
                    other.bases[seat]={'b':home}
                    if home==187:
                        other.bases[1-seat]={'x':64}
                    assert not v._valid(other,seat,orders)
                assert not v._valid(b,seat,dict(orders,**{next(iter(b.bases[seat])):'RECCOLLECTOR'}))
                for kind in ('COLLECTOR','PLANTER'):
                    other=b.copy()
                    other.workers[seat][next(iter(workers))][1:]=[0.,kind]
                    assert not v._valid(other,seat,orders)
                cmd=[{},{}]
                cmd[seat]=orders
                sim=v.step_state(b,*cmd,cfg)
                cash=advance(st,env,cmd)
                assert cash==sim.cash and abs(cash[seat]-80.-sum(loads))<1e-6
                checked.append(dict(turn=t,seat=seat,loads=loads,bank=cash[seat]-80.))
    assert v._g9_bank(62,100.,2,[64],{},1)==0.
    unblocked=v._g9_bank(62,100.,2,[64],{},2)
    blocked=v._g9_bank(62,100.,2,[64],{63:0.},2)
    assert unblocked>blocked>0
    reserve=[0.,0.]
    v._g9_reserve(100.,[(0,1),(1,2)],.0375,reserve)
    assert np.allclose(reserve,[3.75,3.75+92.5*.0375])
    return dict(deposits=checked,free=unblocked,covered=blocked,reserve=reserve)


def probe(module,track,ob,cfg,mode):
    v=module
    if mode!='frozen':
        v._G9_C,v._G9_T,v._G9_M,v._G9_E=flags(mode)
        v._G9_SIDE=1
    tracker,hist=deepcopy(track)
    bel,known=tracker.update(ob)
    x,y,opp=v.encode_root_pair(ob,bel,known,hist,cfg)
    b=v.SimState.from_obs(ob,bel)
    if mode!='frozen':
        v._g9_prepare(b,1,299-ob['step'])
    mv,rc,emv,erc=v._root_logits(ob,opp,x,y)
    gmv,grc,_=v._G4.forward_batch(np.stack([x,y]))
    pred=v.decode_actions(opp,emv,erc,cfg)
    data={}
    for key,m,r in (('root',mv,rc),('mixed',.84*mv+.16*gmv[0],.84*rc+.16*grc[0])):
        plans=v._plans(b,1,m,r,pred,cfg,14)
        data[key]=dict(size=len(plans),right=sum(cmd.get(W)=='RIGHT' for cmd,_ in plans))
    v._TRACKER,v._HIST=deepcopy(track)
    v._G4_PREV=None
    v._G4_SKILL.fill(0.)
    v._CLOCK=lambda:0.
    orders=v.agent(ob,cfg)
    benchmark.validate_actions(orders,ob['players'][1])
    data['chosen']=orders.get(W,'WAIT')
    return data,orders


def replay(v,base,path):
    source=next(z for z in json.loads((PRIOR.parent/'online/evidence/sources.json').read_bytes())
                if z['file'].endswith(SOURCE))
    assert digest(path)==source['sha256']
    obj=json.loads(gzip.decompress(path.read_bytes()))
    frames=obj['steps']
    st,env=benchmark.new_game(source['seed'],300)
    st[0].observation.full_carbon=frames[0][0]['observation']['full_carbon']
    tracker=base.BeliefTracker(1,[q for p in st[0].observation.players for q in p[1].values()])
    hist=base.HistoryTracker()
    rows=[]
    for t in range(299):
        obs=benchmark.observe(st,1,t)
        if t in (254,257,262):
            record=dict(turn=t,position=obs['players'][1][2][W][0])
            control=probe(base,(tracker,hist),obs,env.configuration,'frozen')
            for mode in ('G6','candidates','transport','combined'):
                r=probe(v,(tracker,hist),obs,env.configuration,mode)
                if mode=='G6':
                    assert r==control
                record[mode]=r[0]
            rows.append(record)
        tracker.update(obs)
        hist.update(obs['players'],1)
        orders=[row['action'] or {} for row in frames[t+1]]
        if t==297:
            board=v.SimState.from_obs(obs,st[0].observation.full_carbon)
            arrivals=[b for p,b,k in v._destinations(board,0,orders[0]) if p==64 and b>0]
            assert len(arrivals)==2 and v._valid(board,0,orders[0]) and not base._valid(board,0,orders[0])
        advance(st,env,orders)
        assert st[0].observation.players==frames[t+1][0]['observation']['players']
    return dict(source=source['sha256'],seed=source['seed'],turns=299,seat=1,
                arrivals=arrivals,worker=W,probes=rows)


def check(folder,baseline,src):
    spec=json.loads((folder/'schedule.json').read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        for mode in MODES[1:]:
            assert build(baseline,Path(tmp)/name(mode),mode)==spec['variants'][mode]
        src9=Path(tmp)/name('combined')
        v=benchmark.load_strategy('test_g9',src9,source=src9.read_bytes())
        base=load_agent(baseline)
        return dict(build=True,synthetic=synthetic(v,base),replay=replay(v,base,src))


if __name__=='__main__':
    folder,baseline,src=map(Path,sys.argv[1:4])
    r=json.loads(json.dumps(check(folder,baseline,src)))
    if '--verify' in sys.argv:
        assert json.loads((folder/'checks.json').read_bytes())==r
    else:
        write(folder/'checks.json',r)
    print('Checked five builds, both engines and three historical positions.')

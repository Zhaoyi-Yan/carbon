"""Boundary and legality tests independent of the final 20 maps."""
from bundle13 import *
from tempfile import TemporaryDirectory


def tests(v):
    def make(side,enemy=True):
        col='COLLECTOR'
        players=[[51,{'A':64,'B':160},{'x':[61,315.,col],'y':[163,328.,col],
                    'u':[94,0.,col],'v':[145,0.,col]},{}],
                 [75,{'C':80,'D':140},{'p':[63,0.,col],'q':[159,0.,col],
                     'r':[161,0.,col],'z':[66,0.,col]} if enemy else {},{}]]
        return v.SimState.from_obs(dict(step=80,player=side,players=players[::1-2*side],
                     trees={},carbon=[32.]*225))
    def valid(b,s,cmd):
        benchmark.validate_actions(cmd,b.to_players()[s])
        assert v._valid(b,s,cmd)
        for u in b.workers[s]:assert v._dest12(b,s,u,cmd) not in b.bases[1-s].values()
    for s in (0,1):
        b=make(s)
        ref={'A':'RECCOLLECTOR'}
        v._G13_FLAGS=1
        assert v._apply13(b,s,ref,{})=={}
        assert ref=={'A':'RECCOLLECTOR'}
        b.cash[s]=29.
        assert v._apply13(b,s,{},{})=={}
        b.cash[s]=30.
        del b.workers[s]['v']
        release=v._apply13(b,s,{},{})
        assert list(release.values())==['RECCOLLECTOR']
        valid(b,s,release)
        v._G13_FLAGS=2
        b=make(s)
        cmd=v._apply13(b,s,{},{})
        assert set(cmd)&{'u','v'}
        valid(b,s,cmd)
        v._G13_FLAGS=4
        cmd=v._apply13(b,s,{},dict(p='UP'))
        valid(b,s,cmd)
        assert 'x' in cmd or 'y' in cmd
        v._G13_FLAGS=15
        cmd=v._apply13(b,s,ref,dict(p='DOWN'))
        valid(b,s,cmd)
        b.step=287
        assert v._apply13(b,s,ref,{})==ref
        assert v._apply13(make(s,False),s,ref,{})==ref
        b=make(s)
        v._G13_FLAGS=8
        assert v._apply13(b,s,ref,{})==ref
        # Invert the position: a possible attacking pair, no local threat.
        rival=1-s
        b.workers[rival]['z'][0]=67
        b.workers[rival]['r'][0]=162
        b.workers[rival]['q'][0]=158
        attack=v._raid13(b,rival,{},v._info13(b,rival),{})
        if hasattr(v,'_worth13'):
            assert not v._worth13(b,rival,{},attack,{})
            obs=dict(step=80,player=s,carbon=b.carbon,players=b.to_players(),trees={})
            v._G13_ROLL=(v._CLOCK(),[True]*225,v.DEFAULT_CFG,obs,np.zeros((5,225)),np.zeros((3,225)))
            assert not v._worth13(b,rival,attack,attack,{})
            assert v._apply13(b,rival,{},{}) in ({},attack)
            v._G13_ROLL=None
        valid(b,rival,attack)
        assert attack and len(attack)<=2
        v._G13_FLAGS=0
        assert v._apply13(b,rival,{},{})=={}
    return dict(seats=2,cases=['fund','insufficient','release','light','escape','joint','end','peace',
                               'no_attack','raid','disabled'])


if __name__=='__main__':
    out,base=map(Path,sys.argv[1:3])
    with TemporaryDirectory() as temp:
        dst=Path(temp)/'entry.py'
        meta=build(base,dst,guarded=use_guard(out))
        if (out/'schedule.json').exists():
            assert meta==json.loads((out/'schedule.json').read_bytes())['candidate']
        v=benchmark.load_strategy('test13',dst,source=dst.read_bytes())
        checks=dict(**meta,**tests(v))
    if '--verify' in sys.argv:
        assert json.loads((out/'checks.json').read_bytes())==checks
    else:write(out/'checks.json',checks)
    print(checks)

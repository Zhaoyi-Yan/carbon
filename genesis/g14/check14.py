"""Check reconstruction and the shared candidate contract without playing matches."""
from bundle14 import *
from arena14 import selected


def verify_menu(v):
    # A legal command must pay the same price, have the same prior and
    # obey the same occupancy constraints regardless of who suggested it.
    seen=Counter()
    rng=np.random.default_rng(14107)
    for side in (0,1):
        for turn in (11,47,119,187,284):
            for funds in (29,30,45,80):
                players=[
                    [funds,{'base':64},{'haul':[61,173.,'COLLECTOR'],
                      'light':[78,0.,'COLLECTOR'],'block':[26,0.,'COLLECTOR']},{}],
                    [40,{'other':38},{'p':[76,30.,'COLLECTOR'],'x':[42,180.,'COLLECTOR']},{}]]
                b=v.SimState.from_obs(dict(player=side,step=turn,carbon=[30.]*225,trees={},
                                            players=players[::1-2*side]))
                mv=rng.normal(size=(5,225))
                rc=np.zeros((3,225))
                rc[2,64]=4.
                rc[1,64]=.4
                a=v._plans(b,side,mv,rc,{},v.DEFAULT_CFG,14)
                opts=v._plans(b,side,mv,rc,{},v.DEFAULT_CFG,14,True)
                assert a[0]==opts[0] and all(pair in opts for pair in a)
                assert len(opts)==len({tuple(sorted(cmd.items())) for cmd,_ in opts})
                if turn in (11,284):assert opts==a
                for cmd,prior in opts:
                    assert v._valid(b,side,cmd)
                    assert 'base' not in cmd or funds>=30
                    assert all(v.move_pos(p,v.ACT_TO_IDX[cmd.get(w)])!=38
                               for w,(p,c,k) in b.workers[side].items())
                    if (cmd,prior) not in a:
                        seen['new']+=1
                        # The same _plans search with a wide beam enumerates
                        # the complete small team and includes the exact score.
                        all_plans=v._plans(b,side,mv,rc,{},v.DEFAULT_CFG,500)
                        assert any(o==cmd and abs(x-prior)<1.e-6 for o,x in all_plans)
                    seen['orders']+=1
                seen['boards']+=1
    assert seen['new']>0
    return dict(seen)


def verify_build(folder,base):
    arm,sha=selected(folder)
    with TemporaryDirectory() as tmp:
        results={}
        for name in ('core','unified'):
            f=Path(tmp)/(name+'.py')
            meta=build(base,f,name)
            data=f.read_bytes()
            results[name]=meta
            assert json.loads((folder/'protocol.json').read_bytes())['versions'][name]==meta['sha256']
            # The scoring, rollout and final selection must be identical in both arms.
            source=f.read_text()
            tail=source[source.index('def _g4_refine('):].replace('cfg,14,True)','cfg,14)')
            if name=='core':
                control=tail
            else:
                assert tail==control
                policy=benchmark.load_strategy('unit14',f,source=data)
                checks=verify_menu(policy)
        assert results[arm]['sha256']==sha
        return dict(**results[arm],variants=results,menu=checks)


if __name__=='__main__':
    folder,base=map(Path,sys.argv[1:3])
    results=verify_build(folder,base)
    if '--verify' in sys.argv:
        assert results==json.loads((folder/'checks.json').read_bytes())
    else:write(folder/'checks.json',results)
    print(results['arm'],results['menu'])

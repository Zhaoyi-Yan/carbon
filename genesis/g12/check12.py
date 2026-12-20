"""Build checks plus live state tests, independent of game outcomes."""
from common12 import *
from bundle12 import build
from tempfile import TemporaryDirectory
from forks12 import source


def test(v,folder):
    checks=0
    counters=0
    doubles=0
    for g,r in zip(source(),readlog(folder/'forks.jsonl.gz'),strict=True):
        if r.get('excluded'):continue
        s,w,t=r['side'],r['worker'],r['t']
        st,env=benchmark.new_game(g['seed'],300)
        for a,cash in g['actions_and_post_cash'][:t]:
            assert advance(st,env,a)==cash
        b=v.SimState.from_obs(benchmark.observe(st,s,t))
        native=r['branches']['original'][0][0]
        modes,routes=v._choices12(b,s,native[s],w)
        assert set(modes)==set(MODES[1:])
        assert v._d12(b.workers[s][w][0],b.bases[s].values())==r['distance']
        counter=v._hunt12(b,s,w,native[1-s])
        if counter:
            assert v._valid(b,1-s,counter[0])
            assert counter==v._hunt12(b,s,w,native[1-s])
            counters+=1
            doubles+=int(counter[1]==2)
        for mode,(order,path,guard) in modes.items():
            assert order==r['branches'][mode][0][0][s] and v._valid(b,s,order)
            assert path[0]==v._dest12(b,s,w,order) and path[-1] in b.bases[s].values()
            assert all(y in v.NB4[x] for x,y in zip(path,path[1:]))
            assert len(set(path))==len(path)
            assert len(path)==r['distance'] or (mode=='detour' and 0<len(path)-r['distance']<=2)
            assert len(path)<=299-t
            assert all(j!='COLLECTOR' or h>r['load'] or v.RING_DIST[path[0]][p]>1
                       for p,h,j in b.workers[1-s].values())
            mission=(w,mode,guard,path,t+2)
            assert v._commit12(b,s,order,mission)==order
            mem=v._G12_NEXT
            next_b=b.copy()
            next_b.step+=1
            next_b.workers[s][w][0]=path[0]
            assert v._resume12(next_b,s)==mission
            assert v._resume12(next_b,s) is None
            for case in ('side','skipped','dead','empty','diverted'):
                bad=next_b.copy()
                v._G12_NEXT=mem
                if case=='skipped':bad.step+=1
                if case=='dead':del bad.workers[s][w]
                if case=='empty':bad.workers[s][w][1]=0.
                if case=='diverted':bad.workers[s][w][0]=path[1]
                assert v._resume12(bad,1-s if case=='side' else s) is None
            checks+=1
    assert checks and counters
    # The last turn of the liquidity correction is 99, both seats.
    if hasattr(v,'_capital12'):
        b.step=100
        assert all(v._capital12(b,i)==0. for i in (0,1))
        b.step=8
        b.workers[0]={'a':[45,0.,'COLLECTOR']}
        b.cash[0]=0.
        low=v._capital12(b,0)
        b.cash[0]=60.
        assert low<v._capital12(b,0)
        assert v._expand12([b],0)[0]==-v._expand12([b],1)[0]
    return dict(paths=checks,counters=counters,double_gates=doubles,cancel_tests=checks*5)


if __name__=='__main__':
    out,base=map(Path,sys.argv[1:3])
    with TemporaryDirectory() as tmp:
        dst=Path(tmp)/'entry.py'
        ok=json.loads((out/'opening.json').read_bytes())['adopt']
        meta=build(base,dst,ok)
        assert json.loads((out/'schedule.json').read_bytes())['candidate']==meta
        v=benchmark.load_strategy('test12',dst,source=dst.read_bytes())
        checks=dict(**meta,**test(v,out))
    if '--verify' in sys.argv:
        assert checks==json.loads((out/'checks.json').read_bytes())
    else:
        write(out/'checks.json',checks)
    print(checks)

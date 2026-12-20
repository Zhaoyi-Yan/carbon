"""Verify offline ledger, identity, rollout logs and the single square merger counts."""
from return_path import *

def audit(archive,pool):
    key=read(archive/'direct.json')
    f=pool/key['file']
    assert digest(f)==key['sha256']
    d=json.loads(gzip.decompress(f.read_bytes()))
    frames=d['steps']
    assert key['ids']==[DOU,ME] and len(frames)==300
    ser,events,shared=account(frames,d['configuration'])
    assert events==key['events']
    assert all(abs(x.get('other',0))<=.0051 for seat in ser for x in seat)
    assert all([period(r,a,b) for r in ser]==key['periods'][f'{a}-{b}'] for a,b in PERIODS)
    assert len(shared[0])==1 and not shared[1] and shared[0][0]['step']==298
    branches=list(map(json.loads,gzip.open(archive/'redecision.jsonl.gz')))
    assert {(r['start'],r['mode']) for r in branches}=={(t,m) for t in (254,257,262) for m in ('original','one','return')}
    for r in branches:
        st,env=benchmark.new_game(key['seed'],300)
        st[0].observation.full_carbon=frames[0][0]['observation']['full_carbon']
        for i in range(r['start']):
            play(st,env,[s['action'] or {} for s in frames[i+1]])
        assert st[0].observation.players==frames[r['start']][0]['observation']['players']
        assert len(r['log'])==20
        for t,(a,c) in enumerate(r['log'],1):
            play(st,env,a)
            ps=st[0].observation.players
            assert [p[0] for p in ps]==c
            if str(t) in r['points']:
                assert r['points'][str(t)]['margin']==round(c[1]-c[0],2)
    print('Checked both cash ledgers and 9 branches of 20 steps.')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))

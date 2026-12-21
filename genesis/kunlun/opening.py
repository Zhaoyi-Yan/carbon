"""Force the same observable history on four strategies, then measure just the first decision."""
import gzip,hashlib,json,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'gx'))
from shared import benchmark,read,digest,G4,write
from zerosum_env.envs.carbon import carbon

REF=HERE.parent/'g14/evidence/actions.jsonl.gz'
PROBE=376279398
HASH=dict(G4=G4,X2=read(HERE.parent/'gx/evidence/X2/delivery.json')['sha256'],
          Tingchao='db2c4be3e40dde04917c12cf69742f65f07afacbf472a487d5d2f7594f044eae',
          Chaoxi='2cc49a220e93a4ef83222d731c122d146a7bc2d240e3bbf00a5595e96d012244')

def origin():
    for line in gzip.open(REF):
        g=json.loads(line)
        if g['seed']==PROBE and [p['name'] for p in g['players']]==['G14','G4']:
            return g
    raise AssertionError('no reference')

def advance(st,env,acts):
    for i,a in enumerate(acts):
        benchmark.validate_actions(a,st[0].observation.players[i])
        st[i].action=a
    carbon.compute_next_board(st,env)
    return [p[0] for p in st[0].observation.players]

def run(task):
    name,path,s=task
    assert digest(path)==HASH[name]
    mod=benchmark.load_strategy('diagnostic',path,source=path.read_bytes())
    st,env=benchmark.new_game(PROBE,300)
    log=origin()['actions_and_post_cash']
    same=0
    for t in range(10):
        obs=benchmark.observe(st,s,t)
        a=mod.agent(obs,env.configuration)
        benchmark.validate_actions(a,obs.players[s])
        if t<9:
            acts,cash=log[t]
            same+=int(a==acts[s])
            assert advance(st,env,acts)==cash
    return dict(strategy=name,seat=s,matched_prefix=same,choice=a)

def check(raw):
    assert [(r['strategy'],r['seat']) for r in raw]==[(n,s) for n in HASH for s in (0,1)]
    result=[]
    for row in raw:
        s=row['seat']
        st,env=benchmark.new_game(PROBE,300)
        for t,(acts,cash) in enumerate(origin()['actions_and_post_cash'][:10]):
            if t<9:
                assert advance(st,env,acts)==cash
                continue
            amount,bases,workers,trees=st[0].observation.players[s]
            actions=list(acts)
            actions[s]=row['choice']
            paid=advance(st,env,actions)[s]
            result.append(dict(**row,start=amount,hires=[row['choice'].get(b) for b in bases],
                               original=acts[s],post=paid))
    return dict(seed=PROBE,turn=9,source=digest(REF),files=HASH,rows=result)

if __name__=='__main__':
    out=Path(sys.argv[1])/'opening.json'
    if '--verify' not in sys.argv:
        files=list(map(Path,sys.argv[2:]))
        assert len(files)==len(HASH)
        with ProcessPoolExecutor(3) as pool:
            rows=list(pool.map(run,[(n,p,s) for n,p in zip(HASH,files) for s in (0,1)]))
        write(out,check(rows))
    else:
        logged=read(out)
        assert check([{k:r[k] for k in ('strategy','seat','matched_prefix','choice')} for r in logged['rows']])==logged
    for row in read(out)['rows']:
        print(row['strategy'],row['seat'],row['matched_prefix'],row['hires'],row['post'])

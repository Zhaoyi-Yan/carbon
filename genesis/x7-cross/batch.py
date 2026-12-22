"""Run the fixed, small counterfactual panel. No outcome reporting until all jobs finish."""
from design import *
from types import SimpleNamespace
import gzip
import json
import copy
import forks

def load(name,path):
    digest=XHASH if name=='X7' else VERSIONS[name]
    assert sha(path)==digest
    if name in ('Tingchao','X7'):
        return forks.agent(name,path,DEPTH),['_AGENT']
    src=path.read_text()
    keys=['_TRACKER','_HIST']
    g=name in ('G4','G6')
    if g:
        keys+=['_G4_PREV','_G4_SKILL','_G4_TRACE','_S_STATS']
        for s,r in [('while depth < min(left, 6)',f'while depth < min(left, {DEPTH})'),
                    ('while depth<min(left,9)',f'while depth<min(left,{DEPTH})')]:
            assert src.count(s)==1
            src=src.replace(s,r)
        marker='    replies,weights=_g4_replies(board,1-side,[predicted,worlds[0],backup],weights)'
        warm='\n    if _warming: return {}'
    else:
        marker='        x_me, x_en, opp_obs = encode_root_pair(observation, bel, known, _HIST, cfg)'
        warm='\n        if _warming: return {}'
        # Fail loudly instead of allowing the public wrapper to swallow an exception.
        a,b=src.rsplit('def agent(',1)
        src=a+'def agent('+b.replace('except Exception:', 'except Exception: raise;').replace(
            'raise;\n            return greedy','raise').replace('raise;\n        return {}','raise')
    assert src.count(marker)==1
    m=benchmark.load_strategy('cross_'+name,path,source=src.replace(marker,marker+warm).encode())
    m._warming=True
    if g:
        m._CLOCK=lambda:0.
    else:
        m._SEARCH.horizon=DEPTH
        m.time=SimpleNamespace(perf_counter=lambda:0.)
    return m,keys

def get_plan():
    plan=read(OUT/'plan.json')
    assert plan['versions']==dict(X7=XHASH,**VERSIONS) and plan['depth']==DEPTH
    assert plan['arms']==ARMS and plan['checkpoints']==[10,20,30]
    assert plan['sources']=={f:sha(ROOT/f) for f in SOURCES}
    return plan

def origin(c):
    g=next(g for j,g in enumerate(records(ROOT/c['file'])) if j==c['index'])
    i=c['seat']
    assert g['seed']==c['seed']!=SEED and g['status']=='completed'
    assert g['players'][i]['name']==c['actor'] and g['players'][1-i]['name']==c['foe']
    assert g['players'][1-i]['sha256']==VERSIONS[c['foe']]
    return g['actions_and_post_cash'][:c['t']+1]

def edit(c,arm,j,ps,orders,finished):
    """A carrier leaves the task on its first delivery or death. No second trip override."""
    i=c['seat']
    p,f=ps[i],ps[1-i]
    if c['test']=='restore' and (p[0]>=20 or p[3]):
        finished.update(c['units'])
    for u in c['units']:
        if u not in p[2] or (c['test']=='press' and p[2][u][1]>10):
            finished.add(u)
        elif c['test']!='press' and not p[2][u][1]:
            finished.add(u)
    if c['units'] and len(finished)==len(c['units']):
        return orders[i]
    # A delivered worker must not be rerouted if it loads again.
    subset=dict(p[2])
    for u in finished:
        if u in subset:
            subset[u]=[subset[u][0],0,subset[u][2]]
    ours=intervene(c,arm,j,[p[0],p[1],subset,p[3]],f,orders[i])
    for u in finished:
        assert ours.get(u)==orders[i].get(u)
    return ours

def play(job):
    c,paths=job
    i=c['seat']
    names=['X7',c['foe']][::1-2*i]
    bots=[load(name,paths[name]) for name in names]
    arch=origin(c)
    s,e,v=begin(c['seed'])
    assert mapkey(s[0].observation)==c['layout']
    for t,(actions,cash) in enumerate(arch):
        for k,(m,_) in enumerate(bots):
            m.agent(benchmark.observe(s,k,t),e.configuration)
        if t<c['t']:
            advance(s,e,v,actions,cash)
    digest=finger(s,v)
    ids=idgen._id_dict.copy()
    history=[{key:getattr(m,key) for key in keys} for m,keys in bots]
    refs={id(net):net for m,keys in bots if '_AGENT' in keys for net in (m._NET_MAIN,m._NET_ROLL)}
    results=[]
    for arm in ARMS[c['test']]:
        ss,ee,log=copy.deepcopy((s,e,v))
        idgen._id_dict.clear()
        idgen._id_dict.update(ids)
        assert finger(ss,log)==digest
        for (m,_),hist in zip(bots,history):
            m._warming=False
            m.__dict__.update(copy.deepcopy(hist,refs.copy()))
        seq=[]
        finished=set()
        for j in range(30):
            if j==0:
                proposals=copy.deepcopy(arch[-1][0])
            else:
                proposals=[]
                for k,(m,keys) in enumerate(bots):
                    proposals.append(m.agent(benchmark.observe(ss,k,t+j),ee.configuration))
                    if '_AGENT' in keys:
                        stats=m._AGENT.last_stats
                        assert 0<=stats['d_reached']<=DEPTH and 'early_return' not in stats
            orders=proposals.copy()
            orders[i]=edit(c,arm,j,ss[0].observation.players,proposals,finished)
            now=advance(ss,ee,log,orders,arch[-1][1] if not j and arm=='original' else None)
            seq.append([orders,[p[0] for p in now],proposals[i] if proposals!=orders else None])
            if all(p.status=='DONE' for p in ss):
                break
        results.append(dict(id=c['id'],arm=arm,start=digest,steps=seq))
    assert len({json.dumps(a['steps'][0][0][i],sort_keys=True) for a in results})==len(results)
    return results

if __name__=='__main__':
    plan=get_plan()
    paths=dict(zip(('X7',*OPPS),map(Path,sys.argv[1:]),strict=True))
    assert all(sha(p)==plan['versions'][name] for name,p in paths.items())
    cache=paths['X7'].parent/'cross-cache'/sha(OUT/'plan.json')[:12]
    cache.mkdir(exist_ok=True,parents=True)
    stamp=[sha(Path(__file__)),sha(HERE/'design.py')]
    write(cache/'code.json',stamp)
    tasks=[(c,paths) for c in plan['cases'] if not (cache/str(c['id'])).exists()]
    with ProcessPoolExecutor(4) as pool:
        futures=[(c,pool.submit(play,(c,files))) for c,files in tasks]
        errors=[]
        for c,f in futures:
            try:
                group=f.result()
                write(cache/str(c['id']),group)
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]
    rows=[row for c in plan['cases'] for row in read(cache/str(c['id']))]
    raw=b''.join(json.dumps(r,separators=(',',':')).encode()+b'\n' for r in rows)
    out=OUT/'branches.jsonl.gz'
    if out.exists():
        assert gzip.decompress(out.read_bytes())==raw
    else:
        out.write_bytes(gzip.compress(raw,mtime=0))
    print(len(rows),sum(len(r['steps']) for r in rows))

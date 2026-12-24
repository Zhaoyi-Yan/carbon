"""All games must be present. Independent referee replay and map-paired summary."""
from core import *
import csv, io, statistics
from collections import defaultdict
from arena10 import NAME,FOES
import arena

def mean(seq):
    a=list(seq)
    return round(float(np.mean(a)),3) if a else None

def wdl(rows):
    return {k:sum(r['outcome']==k for r in rows) for k in ['W','D','L','fault']}

def replay(job,g,hashes,engine):
    assert job['seed']==g['seed'] and g['engine_sha256']==engine
    k=job['seat'];foe=job['foe']
    assert [p['name'] for p in g['players']][::1-2*k]==[NAME,foe]
    assert all(p['sha256']==hashes[p['name']] for p in g['players'])
    s,e=benchmark.new_game(g['seed'],300)
    assert layout(s[0].observation.full_carbon)==job['layout']
    from zerosum_env.envs.carbon import carbon
    assert g['turns']==len(g['actions_and_post_cash'])
    delta={0:0};dirs={None:(0,0),'UP':(-1,0),'DOWN':(1,0),'LEFT':(0,-1),'RIGHT':(0,1)}
    cash=[80,80];bank=np.zeros(2);cost=np.zeros(2)
    assert e.configuration.recCollectorCost==e.configuration.recPlanterCost==30
    assert e.configuration.moveCost==e.configuration.smeltCost==0
    for t,(a,c) in enumerate(g['actions_and_post_cash'],1):
        players=s[0].observation.players
        bases={v:i for i,p in enumerate(players) for v in p[1].values()}
        for i,p in enumerate(players):
            benchmark.validate_actions(a[i],p)
            s[i].action=a[i]
            cost[i]+=30*min(sum(b in a[i] for b in p[1]),10-len(p[2]),int(p[0]//30))
            for uid,(q,load,role) in p[2].items():
                if not load or role!='COLLECTOR':continue
                dy,dx=dirs[a[i].get(uid)]
                destination=(q//15+dy)%15*15+(q%15+dx)%15
                if destination in bases:bank[bases[destination]]+=load
        carbon.compute_next_board(s,e)
        cash=[v[0] for v in s[0].observation.players]
        assert c==cash
        delta[t]=round(c[k]-c[1-k],2)
    ok=g['status']=='completed' and not any(p['failure'] for p in g['players'])
    if ok:
        assert g['cash']==cash and g['scores']==[p.reward for p in s]
        assert g['turns']==299 or all(p.status=='DONE' for p in s)
        assert g['winner']==(None if s[0].reward==s[1].reward else int(s[1].reward>s[0].reward))
    outcome=('D' if g['winner'] is None else 'W' if g['winner']==k else 'L') if ok else 'fault'
    p=g['players'][k]
    r=dict(index=job['index'],opponent=foe,seed=g['seed'],seat=k,turns=g['turns'],status=g['status'],
             outcome=outcome,cash=cash[k],enemy=cash[1-k],margin=delta[g['turns']],complete=ok and g['turns']==299,
             pair=False,init=p['init_seconds'],seconds=p['total_act_seconds'],calls=p['calls'],slow=p['slow_steps'],
             max_seconds=p['max_act_seconds'],failure=str(p['failure']) if p['failure'] else '',
             enemy_failure=str(g['players'][1-k]['failure']) if g['players'][1-k]['failure'] else '')
    b=bank[k]-bank[1-k];h=cost[1-k]-cost[k]
    r.update(bank=round(b,2),hire=round(h,2),tree=round(r['margin']-h-b,2))
    for a,z in [(0,50),(50,100),(100,250),(250,279),(279,299)]:
        r[f't{a}_{z}']=round(delta[z]-delta[a],2) if z in delta else None
    return r

def summary(rs):
    seeds=sorted({r['seed'] for r in rs})
    for seed in seeds:
        pair=[r for r in rs if r['seed']==seed]
        assert len(pair)==2 and {r['seat'] for r in pair}=={0,1}
        if all(r['complete'] for r in pair):
            for r in pair:r['pair']=True
    valid=[r for r in rs if r['pair']]
    pairs=[]
    for seed in seeds:
        a,b=sorted([r for r in rs if r['seed']==seed],key=lambda r:r['seat'])
        pairs.append(dict(seed=seed,seat0=a['outcome'],seat1=b['outcome'],margins=[a['margin'],b['margin']],valid=a['pair'],
                    mean=mean([a['margin'],b['margin']]) if a['pair'] else None))
    valid_maps=[p['mean'] for p in pairs if p['valid']]
    ci=None
    if valid_maps:
        draws=np.random.default_rng(20261224).choice(valid_maps,(20000,len(valid_maps))).mean(1)
        ci=np.quantile(draws,[.025,.975]).round(2).tolist()
    return dict(all=wdl(rs),full_games=wdl([r for r in rs if r['complete']]),paired=wdl(valid),
                left=wdl([r for r in valid if r['seat']==0]),right=wdl([r for r in valid if r['seat']==1]),
                n_pairs=len(valid_maps),map_positive=sum(v>0 for v in valid_maps),map_interval=ci,
                games=len(rs),pair_means=pairs,results={f:mean(r[f] for r in valid) for f in ['margin','bank','tree','hire','t0_50','t50_100','t100_250','t250_279','t279_299']})
def main():
    benchmark.configure_engine()
    from zerosum_env.envs.carbon import carbon
    engine=arena.engine_fingerprint(carbon)
    spec=read(E/'schedule.json')
    assert spec['plan']==sha(E/'plan.json') and spec['hashes'][NAME]==read(E/'delivery.json')['sha256']
    f=E/'games.jsonl.gz'
    with gzip.open(f) as z:games=list(map(json.loads,z))
    assert len(games)==len(spec['schedule'])==40
    rows=[replay(job,g,spec['hashes'],engine) for job,g in zip(spec['schedule'],games)]
    summary_by={foe:summary([r for r in rows if r['opponent']==foe]) for foe in FOES}
    times=dict(calls=sum(r['calls'] for r in rows),max=max(r['max_seconds'] for r in rows),
        mean=sum(r['seconds'] for r in rows)/max(1,sum(r['calls'] for r in rows)),
        slow=sum(r['slow'] for r in rows),failures=sum(bool(r['failure']) for r in rows))
    text=io.StringIO()
    w=csv.DictWriter(text,list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    path=E/'games.csv'
    if path.exists():assert path.read_text()==text.getvalue()
    else:path.write_text(text.getvalue())
    save(E/'results.json',dict(schedule=sha(E/'schedule.json'),engine=engine,raw=sha(f),csv=sha(path),script=sha(Path(__file__)),
        all=wdl(rows),paired=wdl([r for r in rows if r['pair']]),timing=times,versus=summary_by))
    for k,r in summary_by.items():print(k,r['all'],r['paired'],r['left'],r['right'],r['results'],r['map_positive'],r['map_interval'])
    print('X10 time',times)
if __name__=='__main__':main()

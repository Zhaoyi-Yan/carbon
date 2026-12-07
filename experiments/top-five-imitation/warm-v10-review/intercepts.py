"""Decompose actual collision loot into positioning, exposure and conversion."""
import collections
import gzip
import json
from ledger import HERE, new_game, referee_events
from probe import advance
from capture import _seize_distance as distance


def audit(path,tag,sha):
    samples=[];events=[]
    with gzip.open(path) as f:
        for line in f:
            r=json.loads(line)
            st,env=new_game(r['seed'],300)
            panel=[collections.Counter(),collections.Counter()]
            history=[];log=[]
            with referee_events(log):
                for t,(joint,cash) in enumerate(r['actions_and_post_cash']):
                    ps=st[0].observation.players
                    for s in (0,1):
                        lights=[p for p,v,k in ps[s][2].values() if k=='COLLECTOR' and v<=32]
                        heavies=[q for q,c,k in ps[1-s][2].values() if k=='COLLECTOR' and c>=100]
                        panel[s]['heavy_opponent_turns']+=len(heavies)
                        panel[s]['light_heavy_pair_turns']+=len(lights)*len(heavies)
                        panel[s]['covered_heavy_turns']+=sum(any(distance(p,q)<=2 for p in lights) for q in heavies)
                        for u,(p,load,role) in ps[s][2].items():
                            if role!='COLLECTOR' or load>32:continue
                            panel[s]['light_turns']+=1
                            homes=[min(distance(p,q) for q in pl[1].values()) for pl in ps]
                            panel[s]['light_forward_turns']+=homes[s]>homes[1-s]
                            for q,c,k in ps[1-s][2].values():
                                if k=='COLLECTOR' and c>=100 and distance(p,q)<=2:
                                    panel[s]['contact_pairs']+=1
                    log.clear();advance(st,env,joint)
                    assert all(abs(p[0]-c)<.005 for p,c in zip(st[0].observation.players,cash))
                    for name,s,n,*rest in log:
                        if name!='loot':continue
                        u,v,other=rest
                        if other==s:continue
                        panel[s]['all_loot']+=n;panel[s]['all_hits']+=1
                        hunter=ps[s][2].get(u);victim=ps[other][2].get(v)
                        klass='other'
                        if hunter and victim and hunter[2]=='COLLECTOR' and victim[2]=='COLLECTOR' and hunter[1]<=32 and victim[1]>=100:
                            klass='target';panel[s]['target_hits']+=1;panel[s]['target_loot']+=n
                            p=hunter[0];q=victim[0]
                            moved=bool(joint[s].get(u))
                            panel[s]['target_moving']+=moved
                            panel[s]['target_waiting']+=not moved
                            for lag in (2,4,6):
                                if len(history)<lag:continue
                                prev=history[-lag]
                                if u in prev[s][2] and v in prev[other][2]:
                                    before=distance(prev[s][2][u][0],prev[other][2][v][0])
                                    panel[s][f'known_lag{lag}']+=1
                                    panel[s][f'outside3_lag{lag}']+=before>3
                        events.append(dict(seed=r['seed'],seat=s,turn=t,side='candidate' if r['players'][s]['sha256']==sha else 'v10',
                                           uid=u,victim=v,loot=round(n,2),kind=klass))
                    history.append(ps)
            for s in (0,1):
                samples.append(dict(seed=r['seed'],seat=s,side='candidate' if r['players'][s]['sha256']==sha else 'v10',stats=panel[s]))
    agg={}
    for side in ('candidate','v10'):
        tot=collections.Counter()
        for r in samples:
            if r['side']==side:tot.update(r['stats'])
        agg[side]=dict(tot)
    return dict(aggregates=agg,per_game=samples,events=events)


if __name__=='__main__':
    out={}
    for key,folder in [('warm',HERE.parent/'warm-v10'),('specialist',HERE)]:
        sha=json.loads((folder/'duels.json').read_text())['candidate_sha256']
        out[key]=audit(folder/'screen-0.jsonl.gz',key,sha)
        print(key,out[key]['aggregates'])
    (HERE/'intercepts.json').write_text(json.dumps(out,separators=(',',':'))+'\n')

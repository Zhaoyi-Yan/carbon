"""Trace the original fate of cargo when an adjacent collector defers a deposit."""
import collections
import gzip
import json
from pathlib import Path

from ledger import HERE, carbon, new_game
from probe import advance
from return_choice import _DOCK_LAND, _DOCK_MOVES, _dock_offer


def collect(path):
    rows = []
    with gzip.open(path) as f:
        for line in f:
            r=json.loads(line)
            seats=[i for i,p in enumerate(r['players']) if p['sha256'].startswith('11bd5b59')]
            assert len(seats)==1
            side=seats[0];state,env=new_game(r['seed'],300);history=[]
            for t,(joint,cash) in enumerate(r['actions_and_post_cash']):
                history.append(state[0].observation.players)
                advance(state,env,joint)
            history.append(state[0].observation.players)
            for t,(joint,cash) in enumerate(r['actions_and_post_cash']):
                own,foe=history[t][side],history[t][1-side]
                home=set(own[1].values())
                acts=joint[side]
                offer=_dock_offer(dict(step=t, player=side, players=history[t]), env.configuration, acts)
                dest={u:_DOCK_LAND[p][_DOCK_MOVES.index(acts.get(u))] for u,(p,_,_) in own[2].items()}
                for u,(p,c,role) in own[2].items():
                    choices=[q for q in _DOCK_LAND[p][1:] if q in home]
                    if role!='COLLECTOR' or c<30 or p in home or dest[u] in home or not choices:
                        continue
                    block=min([(int(any(x==q for k,x in dest.items() if k!=u)),int(any(own[1][k]==q for k in acts if k in own[1])),q) for q in choices])
                    tag='end';delay=None;amount=0.;fate=None
                    for tt in range(t,len(history)-1):
                        p1,c1,_=history[tt][side][2][u]
                        a=r['actions_and_post_cash'][tt][0][side].get(u)
                        q=_DOCK_LAND[p1][_DOCK_MOVES.index(a)]
                        if q in home:
                            tag='bank';delay=tt-t;amount=c1;break
                        if u not in history[tt+1][side][2]:
                            tag='removed'
                            survivor=next(((s,val) for s in (0,1) for pos,val,k in history[tt+1][s][2].values() if pos==q),None)
                            fate='our_worker' if survivor and survivor[0]==side else 'rival_worker' if survivor else 'other'
                            break
                    rows.append(dict(seed=r['seed'],seat=side,t=t,uid=u,load=round(c,2),friendly=block[0],hire=block[1],
                               safety_offer=bool(offer and offer[1]==u),d=dest[u],p=p,home=block[2],contested=any(pos in _DOCK_LAND[dest[u]] and k=='COLLECTOR' and val<=c for pos,val,k in foe[2].values()),
                               fate=tag,recipient=fate,delay=delay,amount=round(amount,2)))
    return rows


if __name__=='__main__':
    data={}
    for name, path in [('warm','warm-v10/screen-0.jsonl.gz'),('scratch','vs-v10/standard.jsonl.gz')]:
        r=collect(HERE.parent/path);data[name]=r
        for test in ('all','removals','last10','risk','unblocked'):
            items=[v for v in r if test=='all' or test=='removals' and v['fate']!='bank' or test=='last10' and v['t']>=289 or test=='risk' and v['contested'] or test=='unblocked' and not (v['friendly'] or v['hire'])]
            print(name,test,len(items),collections.Counter((v['friendly'],v['hire']) for v in items), collections.Counter((v['fate'],v['recipient']) for v in items))
    (HERE/'transport.json').write_text(json.dumps(data,separators=(',',':'))+'\n')

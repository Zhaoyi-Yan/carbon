"""Track collection and movements of cargo from actual referee events."""
import collections
import gzip
import json
import statistics
from ledger import HERE, new_game, carbon, referee_events
from probe import advance


def analyze(r,sha):
    side=[a['sha256'] for a in r['players']].index(sha)
    st,env=new_game(r['seed'],300);log=[];tot=[collections.Counter(),collections.Counter()];check={}
    with referee_events(log):
        for t,(acts,cash) in enumerate(r['actions_and_post_cash'],1):
            before = st[0].observation.players
            for s, pl in enumerate(before):
                for uid, (pos, load, role) in pl[2].items():
                    if role == 'COLLECTOR':
                        tot[s]['collector_turns'] += 1
                        if uid not in acts[s]:
                            tot[s]['collector_waits'] += 1
            log.clear();advance(st,env,acts)
            for event,s,val,*detail in log:
                if event in ('harvest','enemy_tree','bank','base_collision'):
                    tot[s][event]+=val
                    if event == 'harvest' and val > 0:
                        tot[s]['positive_harvests'] += 1
                elif event=='loot':
                    tot[s]['enemy_loot' if detail[2]!=s else 'own_transfer']+=val
                elif event=='death':
                    tot[s]['deaths']+=1
                    tot[s]['cargo_at_removal']+=val
            assert all(abs(c-p[0])<.005 for c,p in zip(cash,st[0].observation.players))
            if t in (50,100,150,200,250,299):
                check[t]={k:round(tot[side][k]-tot[1-side][k],2) for k in sorted(set(tot[side])|set(tot[1-side]))}
    return dict(seed=r['seed'],seat=side,panel=check,totals=tot)


if __name__=='__main__':
    p=HERE.parent/'warm-v10'
    sha=json.loads((p/'training.json').read_text())['candidate_sha256']
    with gzip.open(p/'screen-0.jsonl.gz') as f:
        rows=[analyze(json.loads(line),sha) for line in f]
    out={t:{k:round(statistics.mean(r['panel'][t].get(k,0) for r in rows),2) for k in set().union(*(r['panel'][t].keys() for r in rows))} for t in rows[0]['panel']}
    (HERE/'cargo.json').write_text(json.dumps(dict(mean=out,games=rows),indent=2)+'\n')
    print(out)

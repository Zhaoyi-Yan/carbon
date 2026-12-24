"""Fixed-state analysis only. No response to the diagnostic counterfactual commands is played."""
from core import *
import rollout as ro
from collections import defaultdict,Counter

def samecell(st,d):
    cells=defaultdict(list)
    for slot,m in d.items():
        dest=int(ro.nm.NEXT[st['ship_pos'][slot],m])
        cells[dest].append(None if st['planter'][slot] else float(st['carbon'][slot]))
    all_pairs=sum(len(l)-1 for l in cells.values())
    def wiped(group):
        c=[v for v in group if v is not None]
        return not c or c.count(min(c))>1
    fatal=sum(len(l) for l in cells.values() if len(l)>1 and wiped(l))
    return all_pairs,fatal

def main():
    ro.init();net=ro.net
    src=GEN/'gx8/evidence/holdout.jsonl.gz'
    layout_set={row['layout'] for row in read(E/'plan.json')['maps']}
    seen=set(); seeds=[];stats=Counter()
    with gzip.open(src) as f:
        for row in map(json.loads,f):
            seed=row['seed']
            if seed in seen or len(row['actions_and_post_cash'])!=299:continue
            seen.add(seed);seeds.append(seed)
            w=ro.World(seed)
            assert layout(w.s.carbon) not in layout_set
            for t,(actions,cash) in enumerate(row['actions_and_post_cash']):
                for p in [0,1]:
                    x=w.e[p].update(w.s.observation(p))
                    if t%3!=1:continue
                    st=net.encode(x,net.fast(ro.nm.planes_of(x)))
                    full=net.decode(st)
                    moves=full['moves']; rec=full['recruit']
                    independent=net.decode(st,first_only=list(moves))['moves']
                    empty=net.decode(st,order=[])['recruit']
                    nohist=dict(x,hist=np.zeros_like(x['hist']),ship_hist=-np.ones_like(x['ship_hist']))
                    out=net.decode(net.encode(nohist,net.fast(ro.nm.planes_of(nohist))))
                    idx=lambda cmd:sum(moves[i]!=cmd[i] for i in moves)
                    extra_a,fatal_a=samecell(st,moves);extra_b,fatal_b=samecell(st,independent)
                    stats.update(dict(states=1,workers=len(moves),queue_changed=idx(independent),
                         queue_team=int(moves!=independent),history_changed=idx(out['moves']),
                         history_team=int(moves!=out['moves'] or rec!=out['recruit']),
                         recruits=len(rec),recruit_changed=sum(rec[i]!=empty[i] for i in rec),
                         extra=extra_a,extra_independent=extra_b,lost=fatal_a,lost_independent=fatal_b))
                w.s.advance(actions)
                assert w.s.cash==cash
            if len(seen)==6:break
    assert len(seen)==6
    save(E/'architecture.json',dict(weights=MODEL,script=sha(Path(__file__)),archive=sha(src),source='gx8/evidence/holdout.jsonl.gz',
        seeds=seeds,timing='step % 3 == 1, both seats',stats=dict(stats),cfg=net.cfg,expanded_values=sum(x.size for x in net.f.values())))
if __name__=='__main__':main()

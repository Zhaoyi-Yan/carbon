"""Check historical C and C-seed2 group coverage at a frozen commit."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
def audit(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['behavior_version'],r['seed'],r['seat']].append(r)
    hist=Counter()
    sign_zero=u_zero=0
    for g in groups.values():
        assert len(g)==4 and len(set(x['layout_sha256'] for x in g))==1
        assert len({x['learner_rng'] for x in g})==4
        assert len({x['opponent_rng'] for x in g})==4
        hist[sum(x['margin']>0 for x in g)]+=1
        sign_zero+=len({(x['margin']>0)-(x['margin']<0) for x in g})==1
        u_zero+=len({x['utility'] for x in g})==1
    return dict(games=len(rows),groups=len(groups),ties=sum(x['margin']==0 for x in rows),
                wins_per_group=[hist[i] for i in range(5)],binary_zero=hist[0]+hist[4],
                ternary_zero=sign_zero,utility_zero=u_zero)
if __name__=='__main__':
    for p in sys.argv[1:]:
        print(Path(p).parent.name,audit(json.loads(Path(p).read_text())))

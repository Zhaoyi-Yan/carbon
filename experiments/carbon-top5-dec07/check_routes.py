"""Check recorded orders, both seats and friendly landings with the assembled scout."""
import argparse,gzip,json,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from benchmark import load_strategy, validate_actions
p=argparse.ArgumentParser()
p.add_argument('index',type=Path)
p.add_argument('archive',type=Path)
args=p.parse_args()
m=load_strategy('scout_candidate',here/'yan-v10-scout.py')
hold={r['id'] for r in json.loads((here/'results/predictor.json').read_text())['games'] if r['split']=='test'}
zero=np.zeros((225,5))
stats={}
for row in json.loads(args.index.read_text()):
    if row['id'] not in hold:continue
    with gzip.open(args.archive/row['file']) as f:frames=json.load(f)['steps']
    both=[]
    for me in (0,1):
        m._ST.clear()
        previous=None
        switches=decisions=0
        for before,after in zip(frames,frames[1:]):
            shared=before[0]['observation']
            obs={k:shared[k] for k in ('players','step','trees')}
            obs.update(player=me,carbon=before[me]['observation']['carbon'])
            own=obs['players'][me]
            recorded=after[me]['action'] or {}
            def arrivals(act):
                positions=[int(m._CT_STEP[v[0],m._CT_ACTIONS.index(act.get(k,'NONE'))]) for k,v in own[2].items()]
                return np.bincount(positions+[v for k,v in own[1].items() if k in act],minlength=225)
            revised=m._scout_play(obs,previous,dict(recorded),zero)
            validate_actions(revised,own)
            submitted=arrivals(revised)
            assert np.all((submitted<=1)|(submitted<=arrivals(recorded)))
            assert all(revised.get(k)==recorded.get(k) for k in own[1])
            switches+=sum(revised.get(k)!=recorded.get(k) for k in own[2])
            decisions+=len(own[2])
            previous=obs['players']
        both.append({'seat':me,'moves':decisions,'changed':switches})
    stats[row['id']]=both
(here/'results'/'scout-legality.json').write_text(json.dumps(stats,indent=2)+'\n')
print(len(stats),'layouts, both seats,',sum(r['moves'] for a in stats.values() for r in a),'worker decisions')

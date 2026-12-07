"""Score the assembled predictor from legal seat observations on held-out layouts."""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from benchmark import configure_engine,limit_math_threads,load_strategy
limit_math_threads()
configure_engine()
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('index',type=Path)
p.add_argument('archive',type=Path)
args=p.parse_args()
m=load_strategy('field_candidate',here/'yan-v10-field.py')
hold=set(json.loads((here/'results'/'field-predictor.json').read_text())['held_layouts'])
results=[]
for row in json.loads(args.index.read_text()):
    with gzip.open(args.archive/row['file']) as f:
        g=json.load(f)
    frames=g['steps']
    initial=frames[0][0]['observation']
    layout=[initial['full_carbon'],[sorted(p[1].values()) for p in initial['players']]]
    sig=hashlib.sha256(json.dumps(layout,separators=(',',':')).encode()).hexdigest()
    if sig not in hold:continue
    for me in (0,1):
        # Run the normal v9 prediction path, omitting expensive action search.
        m._ST.clear()
        tracker=m.BeliefTracker(m._Bel,me)
        previous=None
        good=np.zeros(4)
        logloss=np.zeros(4)
        n=0
        for before,after in zip(frames,frames[1:]):
            ob=before[0]['observation']
            obs={k:ob[k] for k in ('step','players','trees')}
            obs.update(player=me,carbon=before[me]['observation']['carbon'])
            pl,step=obs['players'],obs['step']
            m._fc_track(obs)
            est,known=tracker.step(pl,step,obs['carbon'])
            est,known=m._sense_tree_carbon(tracker.bel,obs,g['configuration'],previous,est,known)
            x=m.encode(pl,step,me,est,known,previous)
            x=np.clip(np.rint(x*100),0,255)*.01
            m._v5_root(obs,est,x,previous)
            current=m._af_predictions(obs,previous)
            opp=1-me
            if pl[me][2]:
                enemy_positions=[w[0] for w in pl[me][2].values()]
                for k,probs in current.items():
                    pos,cargo,_=pl[opp][2][k]
                    if cargo<60 or m._CT_DIST[pos,enemy_positions].min()>2:continue
                    selected=m._CT_ACTIONS.index((after[opp]['action'] or {}).get(k,'NONE'))
                    experts=m._ST['ambush_moves']['pending'][k][2]
                    forecasts=np.vstack([experts,probs])
                    n+=1
                    good+=forecasts.argmax(1)==selected
                    logloss-=np.log(forecasts[:,selected])
            previous=pl
            tracker.set_actions(pl,after[me]['action'] or {})
        results.append({'id':row['id'],'view_seat':me,'n':n,'correct':good.astype(int).tolist(),'nll_sum':logloss.tolist()})
out=here/'results'/'field-held-replies.json'
out.write_text(json.dumps({'order':['field','RyanX','native','adaptive'],'entries':results},indent=2)+'\n')
total=sum(r['n'] for r in results)
print(total, np.sum([r['correct'] for r in results],axis=0)/total, np.sum([r['nll_sum'] for r in results],axis=0)/total)

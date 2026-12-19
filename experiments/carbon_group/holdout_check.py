"""Summarize the fixed 22/20 recipe against 20/20 on the final new maps."""
import json
import numpy as np
from evaluate import ROOT
def main():
    r=[json.loads(s) for s in (ROOT/'holdout96.jsonl').read_text().splitlines()]
    layouts={json.loads(s)['layout'] for p in ('games.jsonl','panel96.jsonl','equal96.jsonl') for s in (ROOT/p).read_text().splitlines()}
    assert len(r)==48 and len(layouts)==92
    assert len({t['layout'] for t in r})==24 and not layouts.intersection(t['layout'] for t in r)
    for i,t in enumerate(r):
        assert t['seat']==i%2 and t['index']==i//2
        assert t['seed']==r[i//2*2]['seed'] and t['layout']==r[i//2*2]['layout']
        assert t['sid']==[22,20] and t['rival']==20 and t['learner_channels']==t['rival_channels']==96
        assert t['turns']==299 or 'DONE' in t['status']
        d=t['scores'][t['seat']]-t['scores'][1-t['seat']]
        assert t['margin']==d
        u=np.sign(d) if 'DONE' in t['status'] else (np.sign(d)+np.tanh(d/1500))/2
        assert abs(t['utility']-u)<1e-12
    idx=np.random.default_rng(20261219).integers(0,24,size=(30000,24))
    for key in ['utility','margin','win']:
        m=np.array([t[key] if key!='win' else int(t['margin']>0) for t in r]).reshape(-1,2)
        print(key, 'mean',m.mean(),'seats',m.mean(0),'CI',np.quantile(m.mean(1)[idx].mean(1),[.025,.975]))
    print('W/D/L',*[sum(np.sign(t['margin'])==value for t in r) for value in [1,0,-1]])
    print('early',sum(t['turns']<299 for t in r))
if __name__=='__main__':main()

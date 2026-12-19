"""Combine verified stages, keeping each swapped pair intact for resampling."""
import json
import sys
from pathlib import Path
from statistics import mean
import numpy as np


def combine(folder):
    stages=[folder,folder/'confirm']
    blobs=[json.loads((d/'review.json').read_text()) for d in stages]
    schedules=[json.loads((d/'schedule.json').read_text()) for d in stages]
    assert schedules[0]['candidate']==schedules[1]['candidate']
    assert schedules[0]['holdout']==schedules[1]['seeds']
    rows=[r for d in stages for r in json.loads((d/'results.json').read_text())['rows']]
    assert len({r['layout_sha256'] for r in rows})==20 and len(rows)==40
    assert all(r['counted'] for r in rows)
    ledgers=[r for blob in blobs for r in blob['ledger']]
    pairs=np.asarray([p['margins'] for blob in blobs for p in blob['maps']])
    assert len(pairs)==20
    sample=pairs[np.random.default_rng(287411).integers(0,20,(50000,20))]
    def interval(a):
        return np.quantile(a,[.025,.975]).round(4).tolist()
    result=dict(stages_passed=[b['promotable_stage'] for b in blobs],
        wins=int((pairs>0).sum()),games=int(pairs.size),mean=round(pairs.mean(),2),
        median=round(float(np.median(pairs)),2),by_seat=(pairs>0).sum(0).tolist(),
        margin_by_seat=pairs.mean(0).round(2).tolist(),positive_maps=int((pairs.mean(1)>0).sum()),
        double_wins=int((pairs>0).all(1).sum()),double_losses=int((pairs<0).all(1).sum()),
        ci95_by_map=dict(margin=interval(sample.mean((1,2))),win_rate=interval((sample>0).mean((1,2)))),
        cash_flows={t:{k:round(mean(r['checkpoints'][t][k] for r in ledgers),2)
                        for k in ledger} for t,ledger in ledgers[0]['checkpoints'].items()},
        time_ms=[],worst=min(ledgers,key=lambda r:r['checkpoints']['299']['cash']))
    for i in range(2):
        p=[r['players'][r['seat']^i] for r in rows]
        result['time_ms'].append(dict(mean=round(1000*sum(x['total_act_seconds'] for x in p)/
                                      sum(x['calls'] for x in p),2),
                                      maximum=round(1000*max(x['max_act_seconds'] for x in p),2),
                                      slow=sum(x['slow_steps'] for x in p)))
    return result


if __name__=='__main__':
    folder=Path(sys.argv[1])
    text=json.dumps(combine(folder),indent=2)+'\n'
    if '--verify' in sys.argv:
        assert (folder/'combined.json').read_text()==text
    else:
        (folder/'combined.json').write_text(text)

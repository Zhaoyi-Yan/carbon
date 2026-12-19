"""Verify a finished batch and decompose final and checkpoint margins."""
import gzip
import json
from pathlib import Path
import statistics
import sys
from common import BASE, ROOT, HERE
from arena_batch import passed, STAGE1, CONFIRM
from batch import report
import numpy as np

# The earlier ledger is an independent engine replay. It returns V2 minus rival;
# the signed cash flows below invert this to show Genesis minus V2 instead.
sys.path.insert(0,str(ROOT/'experiments/orbit-v2'))
from ledger import audit


def summary(records,station):
    rows=[r for r in records if r['seat']==station]
    if not rows:
        return None
    return dict(games=len(rows),wins=sum(g['margin']>0 for g in rows),
                mean=round(statistics.mean(g['margin'] for g in rows),2))


def check(folder,seeds):
    schedule=json.loads((folder/'schedule.json').read_text())
    assert schedule['seeds']==seeds and schedule['baseline']==BASE
    raw=gzip.decompress((folder/'actions.jsonl.gz').read_bytes())
    games=[json.loads(line) for line in raw.splitlines()]
    digest=schedule['candidate']['sha256']
    verified=report(raw,digest,BASE,seeds)
    assert json.loads(json.dumps(verified))==json.loads((folder/'results.json').read_text())
    old={g['layout'] for g in json.loads((ROOT/'experiments/orbit-v2/manifest.json').read_text())}
    old.update(json.loads(b)['layout_sha256'] for b in gzip.open(ROOT/'experiments/orbit-v2/actions.jsonl.gz'))
    for path in (HERE.parent/'evidence').rglob('actions.jsonl.gz'):
        old.update(json.loads(b)['layout_sha256'] for b in gzip.open(path))
    layouts={g['layout_sha256'] for g in games}
    assert len(layouts)==len(seeds) and layouts.isdisjoint(old)
    rows=[r for r in verified['rows'] if r['counted']]
    flows=[]
    for g in games:
        me=int(g['players'][1]['sha256']==digest)
        if not any((row['seed'],row['seat'])==(g['seed'],me) for row in rows):
            continue
        ledger=audit(g)
        assert ledger['seat']==1-me
        flows.append(dict(seed=g['seed'],seat=me,checkpoints={
            t:{k:-val for k,val in row.items()} for t,row in ledger['flow'].items()}))
    result=dict(promotable_stage=passed(verified),summary=verified['summary'],
                seats=[summary(rows,i) for i in (0,1)],maps=[],ledger=flows)
    if rows:
        for seed in sorted({r['seed'] for r in rows}):
            a,b=sorted((r for r in rows if r['seed']==seed),key=lambda r:r['seat'])
            result['maps'].append(dict(seed=seed,margins=[a['margin'],b['margin']]))
        margins=np.array([r['margins'] for r in result['maps']])
        idx=np.random.default_rng(12377).integers(0,len(margins),(50000,len(margins)))
        bootstrap=margins[idx]
        result['map_bootstrap_ci95']=dict(
            margin=np.round(np.quantile(bootstrap.mean((1,2)),[.025,.975]),2).tolist(),
            win_rate=np.round(np.quantile((bootstrap>0).mean((1,2)),[.025,.975]),4).tolist())
        result['time']=[]
        for i in (0,1):
            players=[r['players'][i^r['seat']] for r in rows]
            result['time'].append(dict(
               mean_ms=round(1000*sum(p['total_act_seconds'] for p in players)/sum(p['calls'] for p in players),2),
               max_ms=round(1000*max(p['max_act_seconds'] for p in players),2),
               slow=sum(p['slow_steps'] for p in players)))
        result['average']={t:{k:round(statistics.mean(r['checkpoints'][t][k] for r in flows),2)
                            for k in entry} for t,entry in flows[0]['checkpoints'].items()}
    return result


if __name__=='__main__':
    path=Path(sys.argv[1])
    for folder,seeds in [(path,STAGE1),(path/'confirm',CONFIRM)]:
        reviewed=check(folder,seeds)
        output=json.dumps(reviewed,indent=2)+'\n'
        if '--verify' in sys.argv:
            assert output==(folder/'review.json').read_text()
        else:
            (folder/'review.json').write_text(output)
        print({k:v for k,v in reviewed.items() if k not in ('ledger','average')})
        print(reviewed.get('average',{}).get(299))
        if not reviewed['promotable_stage']:
            break

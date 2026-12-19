"""Post-batch verifier. Replay every normal game and account for both sides' cash."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from study import HERE, V2_SHA, save
from run import BATCHES
sys.path.insert(0,str(HERE.parent/'orbit-v2'))
sys.path.insert(0,str(HERE.parent/'carbon-rebuild'))
from evaluate import report
from ledger import audit


def reconcile(task):
    label,data=task
    hashes=json.loads((HERE/'artifacts.json').read_text())
    cand=hashes[BATCHES[label]]['sha256']
    schedule=json.loads((HERE/'schedule.json').read_text())
    group=schedule['final' if label=='final' else 'split']
    layouts={m['seed']:m['layout'] for m in group}
    games=[json.loads(line) for line in data.splitlines()]
    assert all(g['layout_sha256']==layouts[g['seed']] for g in games)
    res=report(data,cand,V2_SHA,list(layouts))
    # ledger.audit always reports V2 minus rival. Invert every term here.
    by_key={(r['seed'],r['seat']):r for r in res['rows']}
    for game in games:
        seat=int(game['players'][1]['sha256']==cand)
        row=by_key[game['seed'],seat]
        if not row['counted']:
            continue
        r=audit(game)
        assert r['seat']==1-seat
        row['ledger']={step:{k:-v for k,v in items.items()} for step,items in r['flow'].items()}
        assert abs(row['ledger'][299]['cash']-row['margin'])<.01
    rows=[r for r in res['rows'] if r['counted']]
    res.update(sha256=sha256(data).hexdigest(),engine_sha256=games[0]['engine_sha256'])
    s=res['summary']
    if not rows:
        return label,res
    s['seat']=[dict(wins=sum(r['margin']>0 for r in rows if r['seat']==seat),
                    mean=round(mean(r['margin'] for r in rows if r['seat']==seat),2)) for seat in (0,1)]
    s['account']={t:{k:round(mean(r['ledger'][t][k] for r in rows),2) for k in rows[0]['ledger'][t]}
                  for t in rows[0]['ledger']}
    s['timing']={}
    for k,name in ((0,'candidate'),(1,'V2')):
        p=[r['players'][r['seat']^k] for r in res['rows']]
        s['timing'][name]=dict(mean=round(sum(r['total_act_seconds'] for r in p)/sum(r['calls'] for r in p),4),
                               peak=round(max(r['max_act_seconds'] for r in p),4),
                               slow=sum(r['slow_steps'] for r in p),failed=sum(bool(r['failure']) for r in p))
    pair=np.asarray([r['margin'] for r in rows]).reshape(-1,2)
    s.update(double_win=int((pair.min(1)>0).sum()),double_loss=int((pair.max(1)<0).sum()))
    if label=='final':
        rng=np.random.default_rng(1129)
        ids=rng.integers(len(pair),size=(50000,len(pair)))
        s['paired_ci']={}
        for key,values in [('margin',pair.mean(1)),('winrate',(pair>0).mean(1))]:
            s['paired_ci'][key]=np.quantile(values[ids].mean(1),[.025,.975]).round(4).tolist()
    return label,res


def main(folder):
    tasks=[]
    for label in BATCHES:
        f=folder/(label+'.jsonl')
        data=f.read_bytes() if f.exists() else gzip.decompress(f.with_suffix('.jsonl.gz').read_bytes())
        assert len(data.splitlines())==(40 if label=='final' else 6)
        tasks.append((label,data))
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=dict(pool.map(reconcile,tasks))
    lines=['# 逐局分差','', '正值为候选领先 V2。计分要求一张图的两局都正常打满。']
    for label,data in tasks:
        if folder.resolve()!=HERE:
            (HERE/(label+'.jsonl.gz')).write_bytes(gzip.compress(data,mtime=0))
        r=results[label]
        s=r['summary']
        print(label,s['wins'],s['games'],s.get('mean_margin'),s.get('seat'),s.get('positive_pairs'),
              s.get('mean_dead_cargo_us_them'),s.get('account',{}).get(299))
        lines += ['', '## '+label,'','|地图|候选在 0 号位|候选在 1 号位|平均分差|','|---:|---:|---:|---:|']
        for a,b in zip(r['rows'][::2], r['rows'][1::2]):
            def cell(x):
                return f"{x['margin']:+.2f}" if 'margin' in x else f"{x['status']} ({x['turns']})"
            avg=f"{(a['margin']+b['margin'])/2:+.2f}" if a['counted'] else '排除'
            lines.append(f"|{a['seed']}|{cell(a)}|{cell(b)}|{avg}|")
    save('results.json',results)
    (HERE/'games.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    main(Path(sys.argv[1]))

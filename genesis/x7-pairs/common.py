"""Read only the frozen information sets from X7 Forward."""
import csv
import io
import gzip
import json
import os
import sys
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = Path(__file__).resolve().parent
GEN = HERE.parent
FORWARD = GEN/'x7-forward'
BASE = FORWARD/'evidence'
OUT = HERE/'evidence'
sys.path.insert(0,str(FORWARD))
from source import (read, write, sha, digest, rows_for_forks, Book, view, inputs, open_game,
                    records, save, full_layout, K, D, fleet)
from samples import inputs_for_value, FIELDS
import predict as frozen
sys.path.insert(0,str(HERE))
POLICY = BASE/'value.npz'
FROZEN = 'c5eb58be8065802c5eb863d2b32b4e05308069341ea1c187ab1ca7c8b1acb5b1'
ONLINE = GEN/'g6/evidence/online.jsonl.gz'
EXTRA = GEN/'g6/evidence/online-forks.jsonl.gz'
SEED = 62821
FOLDS = 5


def check():
    assert sha(POLICY)==FROZEN==read(BASE/'fit.json')['weights']
    assert sha(BASE/'split.json')==read(BASE/'train_plan.json')['split']
    for k,h in read(BASE/'train_plan.json')['code'].items():
        assert sha(FORWARD/k)==h
    for k,h in read(BASE/'design.json')['scripts'].items():
        assert sha(FORWARD/k)==h


def gpu():
    import torch
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    return torch.device('mps')


def emit(name,rows):
    out=io.StringIO()
    w=csv.DictWriter(out,list(rows[0]),lineterminator='\n')
    w.writeheader()
    for r in rows:
        w.writerow({k:round(float(v),6) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    f=OUT/(name+'.csv')
    if f.exists() or '--verify' in sys.argv:
        assert f.read_text()==out.getvalue(),name
    else:
        f.write_text(out.getvalue())


def get_data(paths,parts):
    all_games=inputs(paths)
    split=read(BASE/'split.json')
    assert len(all_games)==len(split)
    for (m,g),q in zip(all_games,split):
        assert m['game']==q['game'] and m['seed']==q['seed']
        if q['part'] in parts:
            yield q,g


def orders(m,g):
    if m['split']=='local':
        return [x[0] for x in g]
    doc=json.loads(gzip.decompress((g/m['source']).read_bytes()))
    return [[e['action'] or {} for e in state] for state in doc['steps'][1:]]


def load_pairs():
    jobs=[]
    maps={}
    for m,p,a in rows_for_forks():
        if m['seed'] not in maps:
            maps[m['seed']]=full_layout(Book(m['seed']).s[0].observation.full_carbon)
        jobs.append((dict(**m,layout=maps[m['seed']]),p,a,None))
    assert len(jobs)==190 and len(maps)==72
    public={g['seed']:g for g in records(ONLINE)}
    for j,r in enumerate(records(EXTRA),1):
        g=public[r['seed']]
        s,t=r['seat'],r['turn']
        assert s==g['side'] and g['layout_sha256']==r['layout']
        meta=dict(panel='external',case=j,seed=r['seed'],side=s,t=t,style=r['style'],mode='alternate',
                  layout=full_layout(g['initial']),players=['G4',g['opponent']][::1-2*s],
                  versions=['212398c8e2304a47b829f331598f5dcb',None][::1-2*s],parent_match=g['id'],parent_sha=g['sha256'])
        a=[b['steps'] for b in r['branches']]
        jobs.append((meta,g['actions_and_post_cash'][:t],a,g['initial']))
    assert len(jobs)==235
    split=read(BASE/'split.json')
    for key in ['layout','seed']:
        development={m[key] for m, *_ in jobs[:190]}
        external={m[key] for m,*_ in jobs[190:]}
        assert not external & development
        assert not (external | development) & {r[key] for r in split}
    assert len(set(maps.values()))==len(maps)
    # Round-robin within source after a deterministic shuffle of entire map groups.
    index={}
    offset=0
    for group in ('g6','g9','g12','x7'):
        ids={m['seed'] for m,*_ in jobs if m['panel']==group}
        for n,k in enumerate(sorted(ids,key=lambda k:digest('pairs-v1|'+str(k)))):
            index[k]=(n+offset)%FOLDS
        offset+=len(ids)
    for m,p,a,_ in jobs:
        m['fold']=index.get(m['seed'],-1)
        assert len(a)==2 and all(len(arm)==20 for arm in a)
        i=m['side']
        assert a[0][0][0][i]!=a[1][0][0][i] and a[0][0][0][1-i]==a[1][0][0][1-i]
    return jobs

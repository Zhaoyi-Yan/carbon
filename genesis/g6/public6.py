"""Freeze the heavy-board panel, remove previous maps and isolate match groups."""
import gzip
from collections import Counter
from common6 import *
from official import ONLINE, SNAPSHOT, layout


def make_manifest(pool,board,out):
    panel=json.loads(board.read_text())
    top=sorted([dict(id=p['id'],name=p['name'],rank=p['board_rank'])
                for p in panel['strategies']+panel['extra']
                if p['board']=='heavy' and p['board_rank']<=20],key=lambda r:r['rank'])
    assert [p['rank'] for p in top]==list(range(1,21))
    ranks={p['id']:p['rank'] for p in top}
    assert ranks[ONLINE]==11
    old={r['layout'] for r in json.loads((ROOT/'experiments/orbit-v2/manifest.json').read_bytes())}
    data=[]
    summary=Counter()
    skipped=set()
    for g in json.loads((pool/'index.json').read_text()):
        if g['steps']!=299 or set(g['statuses'].values())!={'DONE'}:
            continue
        ids=[g['strategies'][k]['id'] for k in g['order']]
        if not any(k in ranks for k in ids):
            continue
        f=pool/g['file']
        replay=json.loads(gzip.decompress(f.read_bytes()))
        sha=layout(replay['steps'][0][0]['observation'])
        if sha in old or ONLINE in ids:
            skipped.add(g['id'])
            summary['previous' if sha in old else 'own']+=1
            continue
        rr=[ranks.get(p) if not g['strategies'][k]['name'].startswith('yan-QQ') else None
            for k,p in zip(g['order'],ids)]
        if not any(rr):
            continue
        data.append(dict(id=g['id'],game=g['game'],file=g['file'],ranks=rr,layout=sha,sha256=digest(f)))
    data=[r for r in data if r['id'] not in skipped]
    # A match and all identical maps must remain in one partition.
    groups={}
    for r in data:
        a,b=r['id'],r['layout']
        group=groups.get(a,{a}) | groups.get(b,{b})
        for k in group:
            groups[k]=group
    for row in data:
        key=min(groups[row['layout']])
        fraction=int(hashlib.sha256(('g6:'+key).encode()).hexdigest(),16)%100
        row['split']='train' if fraction<75 else ('valid' if fraction<88 else 'test')
        summary[row['split']+'_games']+=1
        summary[row['split']+'_seats']+=sum(bool(rank) for rank in row['ranks'])
    assert all(summary[k+'_seats']>=8 for k in ('train','valid','test'))
    write(out/'manifest.json',data)
    write(out/'panel.json',dict(commit=SNAPSHOT,board_sha=digest(board),index_sha=digest(pool/'index.json'),
          panel=top,counts=summary))
    print(summary)


if __name__=='__main__':
    pool,board,out,older=map(Path,sys.argv[1:])
    if (out/'manifest.json').exists():
        for r in json.loads((out/'manifest.json').read_bytes()):
            assert digest(pool/r['file'])==r['sha256']
    else:
        make_manifest(pool,board,out)
    import data
    import learn
    data.MANIFEST=out/'manifest.json'
    v=runtime(older)
    for split in ('train','valid','test'):
        learn.features(v,pool,out,split)

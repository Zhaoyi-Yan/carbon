"""Freeze both public sources and group repeated layouts before fitting."""
from pathlib import Path
import sys
import hashlib
import gzip
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from concurrent.futures import ProcessPoolExecutor
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(1, str(ROOT))
import benchmark
benchmark.limit_math_threads()
benchmark.configure_engine()
BASE = '826c0d82ea3da9c9eec1005b8bf44645606473d03c16dae07c0f566dc83e0aa2'
REV = 'bc5322dba3c28642f59a9f59e90714daca85ff7e'
YIG = '439bfeacde3d9d5239aa0e408e97c501'
PUBLIC = 'https://github.com/JUZI1/carbon-league-replays'
PARTS = ('train','valid','test')
SPLIT_SEED = 612221
NETS = ('roll','main')


def read(f):
    return json.loads(f.read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def save(f, item):
    if f.exists():
        assert read(f) == json.loads(json.dumps(item)), f
    else:
        tmp = f.with_suffix('.writing')
        tmp.write_text(json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        tmp.replace(f)


def module(base):
    assert sha(base) == BASE
    return benchmark.load_strategy('frozen_x4e', base, source=base.read_bytes())


def mapkey(ob):
    a = [15, ob['full_carbon'], [sorted(p[1].values()) for p in ob['players']]]
    return hashlib.sha256(json.dumps(a,separators=(',',':')).encode()).hexdigest()


def inspect_game(job):
    root, v, ids, ranks = job
    assert v['file'] == f"replays/{v['id']}-{v['game']}.json.gz"
    f = root/v['file']
    doc = json.loads(gzip.decompress(f.read_bytes()))
    seq = doc['steps']
    assert len(seq) == 300 and doc['statuses'] == ['DONE','DONE']
    assert [t[0] for t in seq[-1][0]['observation']['players']] == [v['scores'][k] for k in v['order']]
    return dict(file=v['file'], id=v['id'], game=v['game'], ids=ids, ranks=ranks,
                seed=doc['configuration']['randomSeed'], layout=mapkey(seq[0][0]['observation']), sha256=sha(f))


def partition(rows):
    # A repeated seed, match ID OR layout locks all corresponding seats together.
    groups = {}
    for v in rows:
        keys = ['s'+str(v['seed']), 'g'+v['id'], 'm'+v['layout']]
        joined = set(keys)
        for k in keys:
            joined |= groups.get(k, set())
        for k in joined:
            groups[k] = joined
    buckets = defaultdict(list)
    for row in rows:
        buckets[min(groups['m'+row['layout']])].append(row)
    rng = random.Random(SPLIT_SEED)
    for is_yig in (False, True):
        keys = sorted(k for k, group in buckets.items() if any(YIG in r['ids'] for r in group) == is_yig)
        rng.shuffle(keys)
        n = max(1, round(.15*len(keys)))
        for i, key in enumerate(keys):
            for r in buckets[key]:
                r['split'] = 'test' if i<n else 'valid' if i<2*n else 'train'
    for k in ('layout','seed','id'):
        assert len(set((r[k], r['split']) for r in rows)) == len(set(r[k] for r in rows))


def counts(rows):
    parts = {}
    for split in PARTS:
        games = [a for a in rows if a['split'] == split]
        ranks = Counter(r for a in games for r in a['ranks'] if r)
        parts[split] = dict(games=len(games), maps=len(set(a['layout'] for a in games)),
                            states=len(games)*2*298, by_rank=dict(sorted(ranks.items())))
        assert ranks[1] > 0
    return parts


def freeze(out, source):
    f = out/'board.json'
    rank = sorted([a for a in read(f)['strategies'] if a['board']=='heavy' and a['board_rank']<=10],
                  key=lambda a:a['board_rank'])
    assert len(rank)==10 and rank[0]['id']==YIG
    ranks = {a['id']:a['board_rank'] for a in rank}
    rows = read(source/'index.json')
    seen, jobs, excluded = set(), [], Counter()
    for g in rows:
        ids = [g['strategies'][k]['id'] for k in g['order']]
        rr = [ranks.get(i) for i in ids]
        if not any(rr):
            continue
        if (g['id'],g['game']) in seen:
            continue
        seen.add((g['id'],g['game']))
        if g['steps'] != 299 or set(g['statuses'].values()) != {'DONE'}:
            excluded['short'] += 1
        elif any(v['name'].lower().startswith('yan-') for v in g['strategies'].values()):
            excluded['internal'] += 1
        else:
            jobs.append((source, g, ids, rr))
    with ProcessPoolExecutor(5) as pool:
        records = list(pool.map(inspect_game, jobs, chunksize=3))
    partition(records)
    meta = dict(snapshot=PUBLIC, commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=source).strip(),
                index=sha(source/'index.json'), leaderboard='https://117.72.210.134/api/leaderboard',
                board_sha=sha(f), captured=datetime.fromtimestamp(f.stat().st_mtime, timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
                top=[{k:v[k] for k in ('id','board_rank','games','wins','name')} for v in rank],
                matches=len(seen), excluded=excluded, partitions=counts(records), split_seed=SPLIT_SEED)
    save(out/'manifest.json', records)
    save(out/'sources.json', meta)
    print(len(records), meta['partitions'])


if __name__ == '__main__':
    freeze(*map(Path,sys.argv[1:3]))

"""Twelve matched starts, one own deviation, five separately simulated opponents."""
from pathlib import Path
import copy
import gzip
import hashlib
import itertools
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'evidence'
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'x7-cross'))
import batch as cross
from design import (begin, advance, benchmark, both, finger, idgen, intervene, available,
                    mapkey, read, sha, write, XHASH, VERSIONS, DEPTH)

PANEL = ('Tingchao', 'G4', 'G6', 'Seaborgium')
BLIND = 'Deepseek'
NAMES = PANEL + (BLIND,)
HASHES = dict(X7=XHASH, **VERSIONS)
EXCLUDE = ('x7-mix/evidence/roots.json', 'x7-forward/evidence/split.json', 'x7-lanes/evidence/games.json')
ARCHIVE = 'gx/evidence/actions.jsonl.gz'
H = 20
SEED = 731026
INVENTORY = 'efc814998950ac166026e78215291ba34cfddad3d757c2cae1a56976902d3105'


def group(seed):
    cells = begin(seed)[0][0].observation.full_carbon
    a = np.asarray(cells, dtype='<f8').reshape(15, 15)
    return min(hashlib.sha256(np.rot90(z, k).tobytes()).hexdigest()
               for z in (a, a[:, ::-1]) for k in range(4))


def design(inventory):
    assert sha(inventory) == INVENTORY
    used = {r['seed'] for f in EXCLUDE for r in read(ROOT/f) if 'seed' in r}
    blocked = {x['group'] for x in read(ROOT/EXCLUDE[1])}
    pool = [c for c in read(inventory) if c['seed'] not in used and c['test'] in ('press','convoy')
            and BLIND not in (c['actor'], c['foe'])]
    assert all(c['file'] == ARCHIVE for c in pool)
    seeds = sorted({c['seed'] for c in pool})
    assert len(seeds) == 13
    rng = random.Random(SEED)
    strata = list(itertools.product(('press', 'convoy'), (0, 1)))
    # Reject an allocation if a disagreement stratum would offer no choice.
    for _ in range(100):
        rng.shuffle(seeds)
        if all(sum((c['seed'],c['test'],c['seat']) == (seeds[j],*strata[j%4])
                   for c in pool) >= 2 for j in range(4,12)):
            break
    cases = []
    for j, seed in enumerate(seeds[:12]):
        test, seat = strata[j % 4]
        choices = [c for c in pool if (c['seed'],c['test'],c['seat']) == (seed,test,seat)]
        rng.shuffle(choices)
        assert len(choices) >= (1 if j < 4 else 2)
        cases.append(dict(id=j+1, group=group(seed), sample='random' if j < 4 else 'disagreement',
                          options=choices[:1 if j < 4 else 3]))
    groups = {c['group'] for c in cases}
    assert len(groups) == 12 and groups.isdisjoint(blocked)
    return dict(parent='a36ab1988c6a316c080dbf8b821a17ca228d1cc1', archive=sha(ROOT/ARCHIVE),
                exclusions={f:sha(ROOT/f) for f in EXCLUDE}, inventory=INVENTORY, seed=SEED,
                versions=HASHES, depth=DEPTH, horizon=H, screen=list(PANEL), holdout=BLIND,
                selection='highest mean pairwise worker command disagreement, ties by shuffle; no outcomes',
                actions='logged own first move vs one press or lead change; X7 takes over at step 1',
                target='20-step change in own minus opposing cash, alternative minus original',
                predictor='mean of Tingchao, mean(G4,G6), Seaborgium; positive selects alternative',
                comparisons=['always original', 'G4 alone', 'each panel member alone'],
                tests='Deepseek only primary; report both signs and both >=60 in magnitude separately',
                cases=cases)


def restore(c):
    s,e,ledger = begin(c['seed'])
    assert mapkey(s[0].observation) == c['layout']
    history = []
    for t,(actions,post) in enumerate(cross.origin(c)):
        history.append([benchmark.observe(s,k,t) for k in (0,1)])
        if t < c['t']:
            advance(s,e,ledger,actions,post)
    i = c['seat']
    p,f = [s[0].observation.players[k] for k in (i,1-i)]
    original = actions[i]
    assert any(all(c[k] == value for k,value in x.items()) for x in available(t,p,f,original))
    alt = intervene(c, 'press' if c['test']=='press' else 'lead', 0, p, f, original)
    assert [u for u in p[2] if alt.get(u) != original.get(u)] == c['units'][:1]
    return s,e,ledger,history,[original,alt],idgen._id_dict.copy()


def init(files):
    global BOTS
    BOTS = {name:cross.load(name, path) for name,path in files.items()}


def act(name, obs, cfg):
    bot, keys = BOTS[name]
    a = bot.agent(obs, cfg)
    if '_AGENT' in keys and not bot._warming:
        stats = bot._AGENT.last_stats
        assert 0 <= stats['d_reached'] <= DEPTH and 'early_return' not in stats
    return a


def warm(name, seat, history, cfg):
    bot,_ = BOTS[name]
    bot._warming = True
    for obs in history[:-1]:
        act(name, obs[seat], cfg)
    # X7 takes the archived own action at the root, but still updates its tracker.
    bot._warming = name == 'X7'
    result = act(name, history[-1][seat], cfg)
    bot._warming = False
    return result


def disagreement(workers, replies):
    return sum(a.get(u)!=b.get(u) for a,b in itertools.combinations(replies.values(),2)
               for u in workers) / (len(workers)*6)


def screen(c):
    s,e,_,history,_,_ = restore(c)
    k = 1-c['seat']
    replies = {n:warm(n,k,history,e.configuration) for n in PANEL}
    p = s[0].observation.players[k]
    for a in replies.values():
        benchmark.validate_actions(a,p)
    return dict(replies=replies, disagreement=disagreement(p[2],replies))


def simulate(case):
    idx,options = case['id'],case['options']
    screens = [screen(c) for c in options]
    best = max(range(len(options)), key=lambda k:screens[k]['disagreement'])
    c = options[best]
    i = c['seat']
    s,e,ledger,history,ours,ids = restore(c)
    digest = finger(s,ledger)
    warm('X7',i,history,e.configuration)
    replies = {n:warm(n,1-i,history,e.configuration) for n in NAMES}
    assert {n:replies[n] for n in PANEL} == screens[best]['replies']
    # Freeze after the simultaneous first decision. No lookahead into the actual stored future.
    snapshots = {name:{k:getattr(m,k) for k in keys} for name,(m,keys) in BOTS.items()}
    refs = {id(net):net for m,keys in BOTS.values() if '_AGENT' in keys
            for net in (m._NET_MAIN,m._NET_ROLL)}
    rows = []
    for name,arm in itertools.product(NAMES, range(2)):
        ss,ee,v = copy.deepcopy((s,e,ledger))
        idgen._id_dict.clear()
        idgen._id_dict.update(ids)
        assert finger(ss,v)==digest
        names = ['X7',name][::1-2*i]
        for n in names:
            BOTS[n][0].__dict__.update(copy.deepcopy(snapshots[n],refs.copy()))
        seq = []
        for j in range(H):
            if j == 0:
                commands = [ours[arm],replies[name]][::1-2*i]
            else:
                commands = [act(n,benchmark.observe(ss,k,c['t']+j),ee.configuration)
                            for k,n in enumerate(names)]
            now = advance(ss,ee,v,commands)
            assert all(q.status=='ACTIVE' for q in ss) or j==H-1
            seq.append([commands,[p[0] for p in now]])
        rows.append(dict(id=idx, name=name, arm=arm, start=digest, steps=seq))
    return dict(id=idx, screens=screens, selected=best, rows=rows)


def main(args):
    assert len(args) == 7 and __debug__
    inventory,*files = map(Path,args)
    paths = dict(zip(('X7',*NAMES),files,strict=True))
    assert {n:sha(p) for n,p in paths.items()} == HASHES
    plan = design(inventory)
    write(OUT/'plan.json',plan)
    key = sha(OUT/'plan.json')[:10]+'-'+sha(Path(__file__))[:10]
    cache = inventory.parent/'pool-cache'/key
    cache.mkdir(exist_ok=True,parents=True)
    def path(c):
        return cache/(str(c['id'])+'.json')
    tasks = [c for c in plan['cases'] if not path(c).exists()]
    with ProcessPoolExecutor(6,initializer=init,initargs=(paths,)) as pool:
        jobs = [(c,pool.submit(simulate,c)) for c in tasks]
        for c,f in jobs:
            write(path(c), f.result())
    result = [read(path(c)) for c in plan['cases']]
    rows = [r for case in result for r in case.pop('rows')]
    assert len(rows)==120 and sum(len(r['steps']) for r in rows)==2400
    write(OUT/'screen.json',result)
    raw = b''.join(json.dumps(r,separators=(',',':')).encode()+b'\n' for r in rows)
    dest = OUT/'branches.jsonl.gz'
    if dest.exists():
        assert gzip.decompress(dest.read_bytes()) == raw
    else:
        dest.write_bytes(gzip.compress(raw,mtime=0))
    print('Completed 12 roots, 120 paths, 2400 simultaneous turns.')


if __name__=='__main__':
    main(sys.argv[1:])

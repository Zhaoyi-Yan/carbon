"""One Monte Carlo policy-evaluation pass. Prefixes supply positions, never targets."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
GEN = HERE.parent
sys.path.insert(1, str(GEN.parent))
import benchmark
benchmark.limit_math_threads()
benchmark.configure_engine()
from zerosum_env.envs.carbon import carbon

BASE = 'c819025c7d9215613ca018d3951a4f5b382dda9255e17b5bcf14dc325d0e6b27'
REV = 'ba759b69ea838e38fdb256ad1c5aec068c9ca7c5'
TAG = 'carbon-baseline-x8-safe'
PARTS = ('train','validation','test')
ARCH = ['gx8','gx6','gx5','gx4','g14','g13','g12','g11','g10']
THIN = {1,3,6,10,14,18,21}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(f, data):
    s = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
    if f.exists():
        assert f.read_text() == s, f
    else:
        f.write_text(s)


def layout(s):
    ar = np.asarray(s[0].observation.full_carbon, '<f8').reshape(15,15)
    return min(hashlib.sha256(np.rot90(v,k).tobytes()).hexdigest()
               for v in (ar, ar[:,::-1]) for k in range(4))


def games():
    prior = read(GEN/'gx8/evidence/manifest.json')
    old = {r['layout']:r['part'] for r in prior}
    seen = {}
    paths = {}
    jobs = []
    for source in ARCH:
        path = GEN/source/'evidence'/('holdout.jsonl.gz' if 'x' in source else 'actions.jsonl.gz')
        paths[source] = sha(path)
        with gzip.open(path) as f:
            for index, g in enumerate(map(json.loads, f)):
                seed = g['seed']
                # A surviving prefix, irrespective of who later wins.
                if g['turns'] < 278:
                    continue
                code = layout(benchmark.new_game(seed,300)[0])
                prefix = seen.setdefault(code, [])
                if len(prefix) >= 2:
                    continue
                part = old.get(code)
                if source == 'gx8':
                    assert part is None
                    part = 'test'
                elif part in ('test','excluded'):
                    continue
                elif part is None:
                    part = 'validation' if int(code[:8],16)%6 == 0 else 'train'
                assert part in PARTS
                seat = (seed+len(prefix))%2
                prefix.append((source,index))
                meta = dict(source=source, index=index, seed=seed, layout=code, part=part,
                            players=[p['name'] for p in g['players']], seat=seat,
                            roots=[277+seed%3,284+seed%4,291+seed%5])
                jobs.append((meta, g['actions_and_post_cash'][:max(meta['roots'])]))
    for key in ('layout','seed'):
        assert len({(m[key],m['part']) for m, _ in jobs})==len({m[key] for m, _ in jobs})
    return paths, jobs


def initialize(path):
    global M
    assert sha(path) == BASE
    src = path.read_text()
    # Fixed work per root, including candidate order and visibility. Stop before pruning.
    def change(a,b):
        nonlocal src
        assert src.count(a)==1, a
        src=src.replace(a,b)
    change('        depth=1;heavy=0;estimate=.103', '''        return (grid, cands, replies, raw, weights, score, prob, d_my_b, d_op_b)''')
    change('        self._small_batch=time.perf_counter()-t0>0.160', '        self._small_batch=False')
    for x in ('0.200','0.225'):
        change('        self._small_batch |= time.perf_counter()-t0>'+x, '')
    change('    res = _AGENT.act(obs, cfg)', '    return _AGENT')
    src += '\n'+(HERE/'runtime9.py').read_text()
    M = benchmark.load_strategy('frozen9', path, source=src)


def sample(bot, obs):
    bot._cutoff = float('inf')
    bot._x4_cache = {}
    grid, cands, replies, raw, weights, score, prob, home, away = bot._decide(obs, None)
    pid = obs['player']
    order = np.argsort(-score).tolist()
    if len(order)<2:
        return [], None
    # Include a diverse team order, not four variants differing only in one move.
    ref = cands[order[0]][0]
    def distance(i):
        a = cands[i][0]
        return sum(a.get(k)!=ref.get(k) for k in a.keys()|ref.keys())
    alt = max(order,key=distance)
    take = list(dict.fromkeys([order[0],0,order[1],alt,*order]))[:4]
    cols = list(dict.fromkeys([0,*np.argsort(-prob).tolist()]))[:2]
    worlds = [grid[i*len(replies)+j] for i in take for j in cols]
    bot._x4_cache.clear()
    if any(w.done for w in worlds):
        return [], None
    snapshots = []
    depth = 1
    while True:
        if depth in THIN:
            state = [(M._x9_features(w)[::1-2*pid], w.cash[pid]-w.cash[1-pid],
                      bot._liquid(w,pid,home,away)) for w in worlds]
            snapshots.append((depth,state))
        bot._rollout_step_opppersp(worlds,list(range(len(worlds))),pid)
        depth += 1
        if any(w.done for w in worlds):
            if not all(w.step==299 and w.ko_loser == -1 for w in worlds):
                return [], None
            break
    reward = [w.cash[pid]-w.cash[1-pid] for w in worlds]
    meta = dict(t=obs['step'], our=[cands[i][0] for i in take], foe=[replies[j] for j in cols],
                p=prob[cols].tolist(), score=score[take].tolist(), weights=weights[take].tolist(),
                raw=raw[np.ix_(take,cols)].tolist(), final=reward)
    rows = [(d,k//len(cols),k%len(cols),cash,liq,reward[k],np.ravel(x))
            for d,states in snapshots for k,(x,cash,liq) in enumerate(states)]
    return rows, meta


def task(job):
    meta, seq = job
    pid = meta['seat']
    state, env = benchmark.new_game(meta['seed'],300)
    assert layout(state)==meta['layout']
    bot = M.agent(benchmark.observe(state,pid,0),env.configuration)
    bot.tracker = M.ExactMapTracker(pid, bot.cfg)
    data = []
    for t in range(len(seq)+1):
        obs = benchmark.observe(state,pid,t)
        if t in meta['roots']:
            rows, rep = sample(bot,obs)
            if rows:
                data.append((rows,rep))
        else:
            bot.tracker.update(obs)
            bot._x8_older, bot.prev_obs = bot.prev_obs, obs
        if t < len(seq):
            orders,cash = seq[t]
            for k in (0,1):
                state[k].action = orders[k]
            carbon.compute_next_board(state,env)
            assert [p[0] for p in state[0].observation.players]==cash
    return data


def run(path, out, smoke=False):
    hist, jobs = games()
    if smoke:
        initialize(path)
        data = task(jobs[0])
        print('smoke',len(jobs),[(len(rows),r['t']) for rows,r in data])
        assert data
        return
    out.mkdir(parents=True,exist_ok=True)
    save(out/'manifest.json',[m for m,_ in jobs])
    save(out/'design.json',dict(tag=TAG,revision=REV,baseline=BASE,archive=hist,
        features=sha(HERE/'runtime9.py'),code=sha(Path(__file__)),inputs=sha(out/'manifest.json'),
        method='Frozen X8 candidate pool, up to 4 team orders x 2 common first responses. '
               'Both sides then use X8 fast rollout with terminal deposit handling. '
               'Use simulated terminal cash margin, no imitation. Omit root if any arm ends by KO. '
               'X8 holdout layouts reserved for final evaluation. No clock pruning during generation.'))
    sets = {k:[] for k in PARTS}
    info = []
    with ProcessPoolExecutor(5,initializer=initialize,initargs=(path,)) as pool:
        for j, data in enumerate(pool.map(task,jobs)):
            for rows,rep in data:
                for d,a,b,cash,liq,target,features in rows:
                    sets[jobs[j][0]['part']].append([len(info),d,a,b,cash,liq,target,*features])
                info.append(dict(game=j,**rep))
    with gzip.GzipFile(str(out/'roots.jsonl.gz'),'wb',mtime=0) as f:
        for row in info:
            f.write((json.dumps(row,separators=(',',':'))+'\n').encode())
    counts = {}
    for k,v in sets.items():
        ar = np.asarray(v,dtype='<f4')
        assert ar.shape[1]==93 and np.isfinite(ar).all()
        np.save(out/(k+'.npy'),ar)
        ids = set(ar[:,0].astype(int))
        games_used = {info[i]['game'] for i in ids}
        counts[k] = dict(maps=len({jobs[j][0]['layout'] for j in games_used}), games=len(games_used),
                         roots=len(ids),rollouts=int((ar[:,1]==1).sum()),rows=len(ar),
                         sha256=sha(out/(k+'.npy')))
    save(out/'counts.json',dict(sets=counts,roots=sha(out/'roots.jsonl.gz'),design=sha(out/'design.json')))
    print(counts)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),'--smoke' in sys.argv)

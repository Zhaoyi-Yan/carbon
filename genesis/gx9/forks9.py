"""Matched 277-to-299 intervention under the bundled referee, three branches per prefix."""
from selfplay9 import (BASE, HERE, GEN, benchmark, carbon, Path, sys, gzip, json, np,
                       ProcessPoolExecutor, layout, read, save, sha, hashlib)
from types import SimpleNamespace
import csv
import io

START, DEPTH = 277, 4
PAST = GEN/'g9/evidence/actions.jsonl.gz'


def archive(path):
    with gzip.open(path) as f:
        yield from map(json.loads,f)


def cases(out):
    old = read(out/'manifest.json')+read(GEN/'gx8/evidence/manifest.json')
    banned = {r['layout'] for r in old}
    seen = set()
    result = []
    for source,path in [('archive',PAST),('fresh',out/'holdout.jsonl.gz')]:
        for i,g in enumerate(archive(path)):
            if g['turns']<=START:
                continue
            key = layout(benchmark.new_game(g['seed'],300)[0])
            assert key not in banned
            if source=='archive' and key in seen:
                continue
            seen.add(key)
            meta = dict(source=source,index=i,seed=g['seed'],layout=key,
                        prefix_players=[p['name'] for p in g['players']])
            result.append((meta,g['actions_and_post_cash'][:START]))
            if source=='archive' and len(result)==10:
                break
    return result


def init(parent,candidate):
    global modules
    modules = []
    for path,label in [(parent,'frozen'),(candidate,'trial')]:
        src = path.read_text()
        a = '        cap=min(rem_moves,14 if rem_moves<=18 else 10)'
        b = '    _X8_COUNTS[:]=[0,0]'
        assert src.count(a)==src.count(b)==1
        src = src.replace(a,f'        cap=min(rem_moves,{DEPTH})')
        src = src.replace(b,"    if obs.get('_setup'):return _AGENT\n"+b)
        m = benchmark.load_strategy(label,path,source=src)
        # Only this offline comparison uses fixed work. No clock changes in the candidate.
        m.time = SimpleNamespace(perf_counter=lambda:0.)
        modules.append(m)


def next_turn(s,e,orders):
    for i,p in enumerate(s[0].observation.players):
        benchmark.validate_actions(orders[i],p)
        s[i].action = orders[i].copy()
    carbon.compute_next_board(s,e)
    return [p[0] for p in s[0].observation.players]


def play(job):
    (meta,prefix),side = job
    s,e = benchmark.new_game(meta['seed'],300)
    mods = [modules[int(side==i)] for i in (0,1)]
    bots = []
    for i,m in enumerate(mods):
        bot = m.agent(dict(step=0,player=i,_setup=True),e.configuration)
        bot.tracker = m.ExactMapTracker(i,bot.cfg)
        bot._x8_pressure = 0
        bots.append(bot)
    for t,(orders,cash) in enumerate(prefix):
        for i,b in enumerate(bots):
            obs = benchmark.observe(s,i,t)
            b.tracker.update(obs)
            b._x8_older,b.prev_obs = b.prev_obs,obs
        assert next_turn(s,e,orders)==cash
    path = []
    for t in range(START,299):
        orders = []
        for i,m in enumerate(mods):
            m._AGENT = bots[i]
            orders.append(m.agent(benchmark.observe(s,i,t),e.configuration))
        path.append([orders,next_turn(s,e,orders)])
        if any(p.status!='ACTIVE' for p in s):
            break
    return dict(**meta,candidate_seat=side,steps=path)


def audit(case,run):
    meta,prefix = case
    assert all(meta[k]==run[k] for k in meta)
    s,e = benchmark.new_game(meta['seed'],300)
    for orders,cash in prefix:
        assert next_turn(s,e,orders)==cash
    start = cash[0]-cash[1]
    bank,hire = [0.,0.],[0.,0.]
    # The base owner receives every incoming load, including collision proceeds.
    dirs = {None:(0,0),'UP':(-1,0),'DOWN':(1,0),'LEFT':(0,-1),'RIGHT':(0,1)}
    for orders,cash in run['steps']:
        players = s[0].observation.players
        bases = {q:i for i,p in enumerate(players) for q in p[1].values()}
        for i,(p,cmd) in enumerate(zip(players,orders)):
            hire[i] += 30*min(sum(u in cmd for u in p[1]),10-len(p[2]),int(p[0]//30))
            for uid,(q,c,kind) in p[2].items():
                if kind=='COLLECTOR' and c:
                    dy,dx = dirs[cmd.get(uid)]
                    dest = (q//15+dy)%15*15+(q%15+dx)%15
                    if dest in bases:
                        bank[bases[dest]] += c
        assert next_turn(s,e,orders)==cash
    margin = cash[0]-cash[1]
    d = bank[0]-bank[1]
    h = hire[1]-hire[0]
    return np.asarray([margin,d,margin-start-d-h,h]), start


def summary(rows):
    if not rows:
        return dict(n=0)
    a = np.asarray([r['gain'] for r in rows])
    maps = sorted({r['layout'] for r in rows})
    means = np.asarray([np.mean([r['gain'] for r in rows if r['layout']==k]) for k in maps])
    sample = means[np.random.default_rng(92325).integers(len(means),size=(20000,len(means)))].mean(1)
    return dict(n=len(rows),maps=len(maps),mean=float(a.mean()),median=float(np.median(a)),
                better=int(sum(a>.01)),worse=int(sum(a<-.01)),map_mean=float(means.mean()),
                map_ci95=np.quantile(sample,[.025,.975]).tolist(),
                flipped_to_win=int(sum(r['baseline']<=0<r['trial'] for r in rows)),
                flipped_to_loss=int(sum(r['baseline']>0>=r['trial'] for r in rows)),
                economics={k:float(np.mean([r[k] for r in rows])) for k in ('bank','trees','hire')})


def run(out,parent=None):
    inputs = cases(out)
    tag = read(out/'delivery.json')['sha256']
    plan = dict(parent=BASE,candidate=tag,inputs=[m for m,prefix in inputs],archive=sha(PAST),
                fresh=sha(out/'holdout.jsonl.gz'),code=sha(Path(__file__)),start=START,depth=DEPTH,
                protocol='First 10 distinct eligible G9 layouts, then every new pilot game reaching 277. '
                'Warm map history, neutral initial opponent belief. X8/X8 control, then substitute X9 '
                'on one side at a time. Both decide again. Only all-three-complete cases in means.')
    logs = out/'forks.jsonl.gz'
    if parent:
        save(out/'fork-plan.json',plan)
        candidate = out/'yan-QQ-X9.py'
        assert sha(candidate)==tag and sha(parent)==BASE
        jobs = [(case,i) for case in inputs for i in (-1,0,1)]
        with ProcessPoolExecutor(5,initializer=init,initargs=(parent,candidate)) as pool:
            results = list(pool.map(play,jobs))
        with gzip.GzipFile(str(logs),'wb',mtime=0) as f:
            for row in results:
                f.write((json.dumps(row,separators=(',',':'))+'\n').encode())
    # The original batch stopped at JSON export on a NumPy integer. Preserve
    # its source hash and require identical generation and action replay.
    original = out/'fork-collector.py.gz'
    if original.exists() and not parent:
        frozen = gzip.decompress(original.read_bytes())
        assert frozen.split(b'def summary(')[0]==Path(__file__).read_bytes().split(b'def summary(')[0]
        plan['code'] = hashlib.sha256(frozen).hexdigest()
    assert read(out/'fork-plan.json')==plan
    raw = list(archive(logs))
    assert len(raw)==3*len(inputs)
    rows = []
    excluded = []
    for k,case in enumerate(inputs):
        group = raw[3*k:3*k+3]
        assert [r['candidate_seat'] for r in group]==[-1,0,1]
        values = [audit(case,r) for r in group]
        if any(len(r['steps'])!=299-START for r in group):
            excluded.append(case[0])
            continue
        base,start = values[0]
        for i,(trial,prior) in enumerate(values[1:]):
            assert start==prior
            side = 1-2*i
            diff = np.round((trial-base)*side,4)
            # First changed command is attributable to the intervention alone.
            first = None
            for j,(old,new) in enumerate(zip(group[0]['steps'],group[i+1]['steps'])):
                if old[0]!=new[0]:
                    assert old[0][1-i]==new[0][1-i]
                    first = START+j
                    break
            rows.append(dict(**case[0],seat=i,initial=round(start*side,2),first_change=first,
                             baseline=round(base[0]*side,2),trial=round(trial[0]*side,2),
                             gain=diff[0],bank=diff[1],trees=diff[2],hire=diff[3]))
    stats = dict(all=summary(rows),excluded=excluded,sha256=sha(logs))
    for part in ('archive','fresh'):
        stats[part]=summary([r for r in rows if r['source']==part])
    save(out/'fork-results.json',stats)
    stream = io.StringIO()
    writer = csv.DictWriter(stream,list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    if parent or not (out/'forks.csv').exists():
        (out/'forks.csv').write_text(stream.getvalue())
    assert (out/'forks.csv').read_text()==stream.getvalue()
    print('Matched fork audit complete.')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

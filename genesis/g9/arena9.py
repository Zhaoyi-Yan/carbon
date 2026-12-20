"""New maps, swapped seats, frozen opponent, no inspection until all 40 finish."""
import gzip
import statistics
from common9 import *
import random
sys.path.insert(0,str(HERE.parent/'g51'))
from analyze import layout,load_stage
from protocol import BAR as PREVIOUS_BAR

BAR=PREVIOUS_BAR.replace('G5','G9')
SEEDS=random.Random(930287014).sample(range(100_000_000,2_100_000_000),20)


def fresh(out):
    seen=set()
    for manifest in (ROOT/'experiments/orbit-v2/manifest.json',PRIOR/'manifest.json',HERE/'evidence'/'manifest.json'):
        seen.update(r['layout'] for r in json.loads(manifest.read_bytes()))
    for root in (HERE.parent/'evidence',PRIOR,ARCH,HERE/'evidence',HERE.parent/'g4'/'evidence',HERE.parent/'g5'/'evidence',
                 HERE.parent/'g51', ROOT/'experiments/orbit-v2',ROOT/'experiments/orbit-v3'):
        if root.exists():
            for p in root.rglob('actions.jsonl.gz'):
                seen.update(json.loads(b)['layout_sha256'] for b in gzip.open(p))
    seen.update(json.loads(b)['layout_sha256'] for b in gzip.open(PRIOR/'online.jsonl.gz'))
    for root in (HERE.parent,ROOT/'experiments'):
        for name in root.rglob('schedule.json'):
            if HERE9 in name.parents:
                continue
            raw=name.read_text()
            assert not any(str(s) in raw for s in SEEDS),name
    online=json.loads((PRIOR.parent/'online/evidence/sources.json').read_bytes())
    assert not {x['seed'] for x in online}.intersection(SEEDS)
    layouts=[layout(benchmark.new_game(s,300)[0][0].observation) for s in SEEDS]
    assert len(set(layouts))==20 and not set(layouts).intersection(seen)
    return layouts


def freeze(out,baseline):
    frozen(baseline)
    candidate=out/'Genesis-G9.py'
    assert candidate.stat().st_size<10_000_000
    spec=dict(tag=TAG,revision=REV,baseline=G6,seeds=SEEDS,layouts=fresh(out),criterion=BAR,
              candidate=dict(bytes=candidate.stat().st_size,sha256=digest(candidate)),jobs=8)
    spec['variants']=json.loads((out/'variants.json').read_text())
    assert spec['variants']['combined']==spec['candidate']
    spec.update(parent=G6,root_comparison=list(MODES),root_intervals=[[60,140],[140,220],[220,280]],terminal=[289,297,298],
                fork_source=digest(ARCH/'actions.jsonl.gz'),continuation=20)
    path=out/'schedule.json'
    if path.exists():
        assert json.loads(path.read_text())==spec
    else:
        write(path,spec)
    return spec


def run(out,baseline):
    spec=freeze(out,baseline)
    memory=json.loads((out/'memory.json').read_text())
    assert memory['sha256']==spec['candidate']['sha256'] and memory['slow']==0
    assert memory['end']['peak_mib']<512 and memory['load_s']<20
    assert memory['search']['turns']==299 and memory['search']['proposals']>0
    assert memory['search']['paths']+memory['search']['ambushes']>0
    for mode in MODES[1:]:
        assert digest(out/name(mode))==spec['variants'][mode]['sha256']
    assert (out/'forks.jsonl.gz').exists()
    target=out/'arena.jsonl'
    if not target.exists():
        with (out/'arena.log').open('w') as log:
            subprocess.run([sys.executable,str(ROOT/'scripts/selfplay.py'),'--candidate',str(out/'Genesis-G9.py'),
                '--baseline',str(baseline),'--seeds',*map(str,SEEDS),'--jobs',str(spec['jobs']),
                '--record-actions','--output',str(target)],check=True,stdout=log,stderr=subprocess.STDOUT)
    raw=target.read_bytes()
    assert len(raw.splitlines())==40
    (out/'actions.jsonl.gz').write_bytes(gzip.compress(raw,mtime=0))


def summarize(out):
    rows=load_stage(out,SEEDS,G6,TAG,REV)
    layouts=dict(zip(SEEDS,fresh(out)))
    assert all(r['layout']==layouts[r['seed']] for r in rows)
    paired=[r for r in rows if r['counted']]
    def stats(group):
        return dict(games=len(group),wins=sum(r['win'] for r in group),
            draws=sum(r['draw'] for r in group),
            mean_margin=round(statistics.mean(r['margin'] for r in group),2) if group else None)
    seats=[stats([r for r in paired if r['seat']==s]) for s in (0,1)]
    pairs=[[a['seed'],a['margin'],b['margin']] for a,b in zip(paired[::2],paired[1::2])]
    positive=sum(a+b>0 for _,a,b in pairs)
    times=[]
    for s in (0,1):
        group=[r['players'][r['seat']^s] for r in rows]
        times.append(dict(mean_ms=round(1000*sum(p['total_act_seconds'] for p in group)/sum(p['calls'] for p in group),2),
                    max_ms=round(1000*max(p['max_act_seconds'] for p in group),2),slow=sum(p['slow_steps'] for p in group)))
    success=(len(paired)==40 and stats(paired)['wins']>=27 and all(a['wins']>10 for a in seats)
             and positive>=15 and stats(paired)['mean_margin']>0 and times[0]['slow']==0)
    points={}
    for t in (25,50,100,150,200,250,299):
        samples=[r['checkpoints'][t] for r in paired]
        if samples:
            points[str(t)]={k:round(statistics.mean(s[k] for s in samples),2) for k in samples[0]}
    summary=dict(wins=sum(r['win'] for r in rows),draws=sum(r['draw'] for r in rows),
        early=sum(r['turns']<299 and r['status']=='completed' for r in rows),
        faults=sum(r['status']!='completed' for r in rows),paired=stats(paired),seats=seats,
        positive_maps=positive,time=times,stable=success)
    return dict(summary=summary,checkpoints=points,pairs=pairs,rows=rows)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--freeze' in sys.argv:
        print(freeze(folder,Path(sys.argv[2]))['candidate'])
    else:
        if '--verify' not in sys.argv:
            run(folder,Path(sys.argv[2]))
        result=summarize(folder)
        if '--verify' in sys.argv:
            assert json.loads(json.dumps(result))==json.loads((folder/'results.json').read_bytes())
        else:
            write(folder/'results.json',result)
        print(result['summary'],result['checkpoints'])

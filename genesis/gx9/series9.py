"""First challenge versus X8-safe. No replays, restarts or replacements after a loss."""
import json
from pathlib import Path
import random
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'gx8'))
from series8 import arena, ledger, layout
from selfplay9 import TAG, REV, BASE, save, read, sha

POOL = random.Random(932123012).sample(range(100_000_000,2_100_000_000),20)
SEEDS = POOL[:5]
JOBS = 5
ORDER = 923735
RULE = ('Pilot only. First 5 fresh maps, both seats. Count only full 299-move pairs. '
        'Keep all losses and faults. Require >=7/10, >=3/5 each seat, >=4 positive maps, '
        'positive paired mean and zero candidate steps above 1s before further testing. '
        'No automatic promotion or upload.')


def schedule(folder):
    assert subprocess.check_output(['git','rev-parse',TAG+'^{}'],cwd=HERE,text=True).strip()==REV
    old=arena.arena11.SEEDS,arena.arena11.HERE11
    try:
        arena.arena11.SEEDS,arena.arena11.HERE11=POOL,HERE
        layouts = arena.arena11.fresh()[:len(SEEDS)]
    finally:
        arena.arena11.SEEDS,arena.arena11.HERE11=old
    codes = [layout(seed) for seed in SEEDS]
    assert len(set(codes))==len(SEEDS)
    for sub in ('g11','g12','g13','g14','gx','gx4','gx5','gx6','gx7','gx8'):
        d = HERE.parent/sub/'evidence'
        for f in [*d.glob('*schedule.json'),*d.glob('manifest.json')]:
            text = f.read_text()
            assert not any(str(k) in text for k in SEEDS+codes+layouts)
    prior = read(folder/'manifest.json')
    assert not set(codes).intersection(m['layout'] for m in prior)
    assert not set(SEEDS).intersection(m['seed'] for m in prior)
    entry = read(folder/'delivery.json')
    checks = read(folder/'checks.json')
    assert entry['sha256']==checks['sha256'] and entry['parent']==BASE
    assert entry['bytes']<10_000_000 and max(checks['seconds'])<1 and sum(checks['leaves'])>0
    assert entry['fit']==sha(folder/'fit.json') and entry['weights']==sha(folder/'closeout.npz')
    assert entry['builder']==sha(HERE/'build9.py') and entry['inference']==sha(HERE/'outcome9.py')
    assert entry['features']==sha(HERE/'runtime9.py')
    return dict(seeds=SEEDS,layouts=layouts,canonical=codes,jobs=JOBS,order=ORDER,rule=RULE,
                entries=dict(X9=entry,X8safe=dict(tag=TAG,revision=REV,sha256=BASE)),
                profile=sha(folder/'checks.json'),script=sha(HERE/'series9.py'))


def main(folder,parent=None):
    spec = schedule(folder)
    arena.SEEDS,arena.JOBS,arena.ORDER=SEEDS,JOBS,ORDER
    keys = [('X9','X8safe',s,i) for s in SEEDS for i in (0,1)]
    if parent:
        save(folder/'schedule.json',spec)
        file = folder/'yan-QQ-X9.py'
        roster = arena.parse_strategies([f'X9={file}',f'X8safe={parent}'])
        assert all(p.sha256==spec['entries'][p.name]['sha256'] for p in roster)
        arena.collect(folder,spec,{p.name:p for p in roster},'holdout',keys)
    assert read(folder/'schedule.json')==spec
    held = arena.replay(folder,spec,'holdout',keys)['X9']
    s = held['X8safe']['summary']
    ok = (s['paired']['n']==10 and s['paired']['wins']>=7 and min(x['wins'] for x in s['seats'])>=3
          and s['positive_maps']>=4 and s['paired']['mean']>0 and not s['times'][0]['slow'])
    report = dict(selected='X9',screen={},combination=dict(tested=None),games=len(keys),holdout=held,
                  pilot_gate=ok,schedule=sha(folder/'schedule.json'))
    if parent:
        save(folder/'results.json',report)
        (folder/'games.csv').write_text(ledger.ledger(folder))
    assert read(folder/'results.json')==json.loads(json.dumps(report))
    assert (folder/'games.csv').read_text()==ledger.ledger(folder)
    print('Paired games closed and cash replay verified.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

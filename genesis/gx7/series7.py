"""One fixed X7 candidate. Collect both opponents before scoring."""
from pathlib import Path
import sys
import json
import random
import subprocess
from features7 import HERE, DATA, sha, read, save, K
sys.path.insert(1,str(HERE.parent/'gx4'))
import tournament as arena
import ledger

ORDER=797412
SEEDS=random.Random(202612227).sample(range(100_000_000,2_100_000_000),20)
MAPS={'G6':SEEDS[:2],'Tingchao':SEEDS[2:7]}
CAP=5
RULE=('One attempt. G6 on two maps first, then Tingchao on five other maps. '
      'Both seats, no replay replacements. Require a winning record against each rival, '
      'both overall and on complete 299-turn pairs, zero candidate steps over a second '
      'and no faults for either player. Passing allows one placement test only, not promotion.')


def plan(out):
    old=arena.arena11.SEEDS,arena.arena11.HERE11
    try:
        arena.arena11.SEEDS,arena.arena11.HERE11=SEEDS,HERE
        layouts=arena.arena11.fresh()
    finally:
        arena.arena11.SEEDS,arena.arena11.HERE11=old
    previous=read(DATA/'manifest.json')
    assert not set(layouts)&{a['layout'] for a in previous}
    assert not set(SEEDS)&{a['seed'] for a in previous}
    assert read(out/'examples.json')==[g for g in previous if 1 in g['ranks']]
    for sub in ('gx','gx4','gx5','gx6'):
        doc=read(HERE.parent/sub/'evidence'/'schedule.json')
        assert set(SEEDS).isdisjoint(doc['seeds'])
        assert set(layouts).isdisjoint(doc['layouts'])
    file=read(out/'delivery.json')
    fit=read(out/'fit.json')
    assert fit['passed'] and fit['device'].startswith('mps')
    assert read(out/'encoded.json')['script']==sha(HERE/'features7.py')
    assert read(out/'plan.json')['script']==sha(HERE/'fit7.py')
    assert file['builder']==sha(HERE/'build7.py') and file['runtime']==sha(HERE/'runtime7.py')
    assert fit['weights']==sha(out/'policy.npz')==file['weights']
    assert file['bytes']<10_000_000 and file['base']==K==arena.K
    assert read(out/'checks.json')['other_outputs_equal']
    name='G6'
    tag,rev=arena.arena11.TAGS[name]
    assert subprocess.check_output(['git','rev-parse',tag+'^{}'],text=True).strip()==rev
    players={'X7':file,'G6':dict(sha256=arena.BASES[name],tag=tag,commit=rev),
             'Tingchao':dict(sha256=K,url=arena.URL)}
    return dict(entries=players,seeds=SEEDS[:7],layouts=layouts[:7],maps=MAPS,jobs=CAP,order=ORDER,rule=RULE,
                training=sha(out/'fit.json'),validation=sha(out/'checks.json'))


def run(out,paths):
    spec=plan(out)
    arena.SEEDS,arena.JOBS,arena.ORDER=SEEDS[:7],CAP,ORDER
    tasks=[('X7',op,s,i) for op,group in MAPS.items() for s in group for i in (0,1)]
    assert len(tasks)==14
    if paths:
        assert len(paths)==2
        files={'X7':out/'yan-QQ-X7.py','G6':paths[0],'Tingchao':paths[1]}
        roster=arena.parse_strategies([f'{n}={p}' for n,p in files.items()])
        assert all(s.sha256==spec['entries'][s.name]['sha256'] for s in roster)
        save(out/'schedule.json',spec)
        arena.collect(out,spec,{s.name:s for s in roster},'holdout',tasks)
    assert read(out/'schedule.json')==spec
    held=arena.replay(out,spec,'holdout',tasks)['X7']
    gates={}
    for op in MAPS:
        panel=held[op]
        a=panel['summary']
        a.pop('stable',None)
        wins=sum(r['win'] for r in panel['rows'])
        a['all_wins']=wins
        gates[op]=(wins>len(MAPS[op]) and 2*a['paired']['wins']>a['paired']['n']
                   and not a['times'][0]['slow'] and not a['faults'])
    d=dict(selected='X7',games=len(tasks),holdout=held,passed=all(gates.values()),gates=gates,
           screen={},combination={'tested':None},schedule=sha(out/'schedule.json'))
    if paths:
        save(out/'results.json',d)
        (out/'games.csv').write_text(ledger.ledger(out))
    assert read(out/'results.json')==json.loads(json.dumps(d))
    assert (out/'games.csv').read_text()==ledger.ledger(out)
    print('Replayed all 14 logs',gates)
    for k,p in held.items():
        a=p['summary']
        print(k,a['all_wins'],a['paired'],a['seats'],a['times'][0],a['faults'],a['early'])


if __name__=='__main__':
    folder=Path(sys.argv[1])
    run(folder,None if '--verify' in sys.argv else list(map(Path,sys.argv[2:])))

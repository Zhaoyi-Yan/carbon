"""Freeze all 40 starts, run offline with no intermediate analysis, replay each log."""
from pathlib import Path
import sys
import json
import random
import hashlib
import subprocess
import numpy as np

HERE=Path(__file__).resolve().parent
GEN=HERE.parent
sys.path.insert(1,str(GEN/'gx6'))
from series6 import arena,gate,ledger,read,save,sha,BASE,REV,FOE,K,URL
from source6 import benchmark

SEEDS=random.Random(817661944).sample(range(100_000_000,2_100_000_000),20)
MAPS={'G6':SEEDS[:5],'G4':SEEDS[5:10],FOE:SEEDS[10:]}
ORDER=847311
JOBS=5
RULE=('One fixed offline challenge. G6/G4 first, then Kunlun Tingchao. Both seats, no replacements. '
      'Reuse X6 gates. Both players normal through 299 decisions for all pairs. '
      'Tingchao: >=14 wins of 20, >=6 wins per seat, >=8 positive map sums. '
      'G4 and G6 each: >=6 wins of 10, >=2 wins per seat, >=3 positive maps. '
      'Require positive full-pair mean vs each and zero X8 moves over 1 s. '
      'Keep eliminations and timing faults in the raw results. No automatic promotion or upload.')


def layout(seed):
    cells=benchmark.new_game(seed,300)[0][0].observation.full_carbon
    a=np.asarray(cells,dtype='<f8').reshape(15,15)
    return min(hashlib.sha256(np.rot90(b,j).tobytes()).hexdigest() for b in (a,a[:,::-1]) for j in range(4))


def schedule(out):
    old=arena.arena11.SEEDS,arena.arena11.HERE11
    try:
        arena.arena11.SEEDS,arena.arena11.HERE11=SEEDS,HERE
        layouts=arena.arena11.fresh()
    finally:
        arena.arena11.SEEDS,arena.arena11.HERE11=old
    groups=[layout(seed) for seed in SEEDS]
    assert len(set(groups))==20
    manifest=read(out/'manifest.json')
    assert set(groups).isdisjoint(r['layout'] for r in manifest)
    assert set(SEEDS).isdisjoint(r['seed'] for r in manifest)
    for sub in ('g11','g12','g13','g14','gx','gx4','gx5','gx6','gx7'):
        d=GEN/sub/'evidence'
        for f in [*d.glob('*schedule.json'),*d.glob('manifest.json')]:
            s=f.read_text()
            assert not any(str(k) in s for k in SEEDS+groups+layouts),f
    entry=read(out/'delivery.json')
    fit=read(out/'fit.json')
    checks=read(out/'checks.json')
    data=read(out/'data-plan.json')
    assert data['manifest']==sha(out/'manifest.json')
    assert data['revision']==REV and entry['base']==BASE and entry['original']==K
    assert data['features']==entry['runtime']==sha(HERE/'runtime8.py')
    assert entry['builder']==sha(HERE/'build8.py')
    assert data['builder']==sha(HERE/'data8.py')
    assert fit['script']==sha(HERE/'fit8.py') and fit['plan']==sha(out/'fit-plan.json')
    assert fit['device'].startswith('mps') and fit['steps']>0 and not fit['fallback']
    assert fit['chosen_epoch']==min(fit['epochs'],key=lambda e:e['loss'])['epoch']
    assert fit['weights']==entry['weights']==sha(out/'economy.npz')
    assert entry['bytes']<10_000_000 and checks['sha256']==entry['sha256']
    assert checks['steps']==299 and checks['slow']==0 and checks['load_s']<20 and checks['peak_mib']<960
    assert checks['steps_using_x8']>200 and checks['leaves']>0
    opponents={FOE:dict(sha256=K,source=URL)}
    for name,(tag,rev) in arena.arena11.TAGS.items():
        assert subprocess.check_output(['git','rev-parse',tag+'^{}'],cwd=HERE,text=True).strip()==rev
        opponents[name]=dict(tag=tag,commit=rev,sha256=arena.BASES[name])
    return dict(entries=dict(X8=entry,**opponents),seeds=SEEDS,maps=MAPS,layouts=layouts,
                canonical=groups,order=ORDER,jobs=JOBS,rule=RULE,source_commit='937a33a9c98402ec0eff8c4efb77b6095b5eabfa',
                scripts={f:sha(HERE/f) for f in ('series8.py','verify8.py')},
                training=sha(out/'fit.json'),profile=sha(out/'checks.json'),inputs=data['manifest'])


def run(out,paths):
    spec=schedule(out)
    arena.SEEDS,arena.JOBS,arena.ORDER=SEEDS,JOBS,ORDER
    keys=arena.matches(['X8'],MAPS)
    assert len(keys)==len({(k[2],k[3]) for k in keys})==40
    if paths:
        g4,g6,k=paths
        arena.arena11.lock([g4,g6])
        file=out/'yan-QQ-X8.py'
        assert file.stat().st_size==spec['entries']['X8']['bytes']
        roster=arena.parse_strategies([f'X8={file}',f'G4={g4}',f'G6={g6}',f'Tingchao={k}'])
        assert all(p.sha256==spec['entries'][p.name]['sha256'] for p in roster)
        save(out/'schedule.json',spec)
        arena.collect(out,spec,{s.name:s for s in roster},'holdout',keys)
    assert read(out/'schedule.json')==spec
    held=arena.replay(out,spec,'holdout',keys)['X8']
    for group in held.values():
        group['summary'].pop('stable',None)
    gates={k:gate(v['summary'],k==FOE) for k,v in held.items()}
    report=dict(selected='X8',games=len(keys),holdout=held,screen={},combination=dict(tested=None),
                stable=all(gates.values()),gates=gates,schedule=sha(out/'schedule.json'))
    if paths:
        save(out/'results.json',report)
        (out/'games.csv').write_text(ledger.ledger(out))
    assert read(out/'results.json')==json.loads(json.dumps(report))
    assert (out/'games.csv').read_text()==ledger.ledger(out)
    assert len(ledger.ledger(out).splitlines())==41
    print('All 40 outcomes and action logs verified.',gates)


if __name__=='__main__':
    run(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))

"""Lock opponent, maps and evaluation criteria before any arena run."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from export import HERE

ROOT=HERE.parents[1]
TAG='carbon-baseline-genesis-g4'
REV='c7f76304c55af528f0f4fc9d846d19ad00cca354'
G4='3c30a01c041f4ebd1bcb856199f1c0c9b112926128424d236ba2686ac56ddd8d'
POOL=('G4','G4','Orbit-V2','Orbit','v9','G5','G3R','G3','G2')
ROUNDS=4
TRAIN=list(range(632000000,632000000+len(POOL)*ROUNDS))
TEST=[1163095850, 809853155, 436599248, 1882825343, 319982797, 1684664058, 1917788485, 308667729, 1637913711, 1448693912, 102092833, 1498097357, 1400611416, 749737843, 800223486, 668664911, 1315666252, 814866371, 1084536225, 1685007475]
MPS_TRAIN=list(range(636000000,636000000+len(POOL)*ROUNDS))
MPS_TEST=[1057799420, 1469131112, 367066619, 1848512792, 269981613, 1419485151, 1262897000, 1422616187, 2082300113, 914353063, 682130628, 1714095431, 648209005, 236199350, 996456259, 524227830, 468848824, 558957854, 766253469, 2093513298]
BAR='full pairs only, >=27/40 wins, >10/20 each seat, >=15/20 positive pairs, positive mean, no G5 slow steps'


def check(baseline):
    rev=subprocess.check_output(['git','rev-parse',TAG+'^{}'],cwd=ROOT,text=True).strip()
    if rev!=REV or hashlib.sha256(baseline.read_bytes()).hexdigest()!=G4:
        raise ValueError('Incorrect frozen G4')
    schedule=TRAIN+TEST+MPS_TRAIN+MPS_TEST
    assert len(set(schedule))==2*(len(TRAIN)+20)
    assert not any((540000000<=s<540010000 or 631000000<=s<631020000 or 635100000<=s<635220000) for s in schedule)
    for root in (ROOT/'experiments',HERE.parent/'evidence',HERE.parent/'g5'/'evidence',HERE.parent/'g4'/'evidence'):
        for filename in root.rglob('schedule.json'):
            data=filename.read_text()
            assert not any(str(s) in data for s in schedule),filename


def splits(folder):
    metadata=json.loads((folder/'self.json').read_bytes())
    gpu=metadata.get('device','cpu').startswith('mps')
    return (MPS_TRAIN,MPS_TEST) if gpu else (TRAIN,TEST)


def freeze(folder,baseline,candidate):
    assert candidate.stat().st_size<10_000_000
    check(baseline)
    _,seeds=splits(folder)
    spec=dict(candidate=dict(sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
              bytes=candidate.stat().st_size),baseline=G4,revision=REV,tag=TAG,seeds=seeds,
              training=False,criterion=BAR)
    schedule=folder/'schedule.json'
    if schedule.exists() and json.loads(schedule.read_text())!=spec:
        raise ValueError('Frozen schedule mismatch')
    schedule.write_text(json.dumps(spec,indent=2)+'\n')
    return spec


def play(folder,baseline,candidate):
    spec=freeze(folder,baseline,candidate)
    seeds=spec['seeds']
    output=folder/'arena.jsonl'
    if not output.exists():
        with (folder/'arena.log').open('w') as log:
            subprocess.run([sys.executable,str(ROOT/'scripts/selfplay.py'),'--candidate',str(candidate),
                            '--baseline',str(baseline),'--seeds',*map(str,seeds),
                            '--jobs','6','--record-actions','--output',str(output)],
                           check=True,stdout=log,stderr=subprocess.STDOUT)
    raw=output.read_bytes()
    rows=[json.loads(b) for b in raw.splitlines()]
    assert sorted((r['seed'],int(r['players'][0]['sha256']==G4)) for r in rows)==sorted(
           (seed,s) for seed in seeds for s in (0,1))
    assert all({p['sha256'] for p in r['players']}=={spec['candidate']['sha256'],G4} for r in rows)
    (folder/'actions.jsonl.gz').write_bytes(gzip.compress(raw,mtime=0))
    return rows


if __name__=='__main__':
    d=Path(sys.argv[1])
    run=freeze if '--freeze' in sys.argv else play
    name='Genesis-G51-MPS.py' if splits(d)[1]==MPS_TEST else 'Genesis-G51.py'
    run(d,Path(sys.argv[2]),d/name)

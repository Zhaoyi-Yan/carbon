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
TRAIN=[382123715,1753306262,137656166]
TEST=[727948645,1563992088,164977218,988975598,1451436002,1365316292,1657331973,
      381742151,1557248197,925707131,952173833,1282639042,1927979793,270564881,
      315432696,467653348,179511301,1797622259,590986850,880467620]
BAR='full pairs only, >=27/40 wins, >10/20 each seat, >=15/20 positive pairs, positive mean, no G5 slow steps'


def check(baseline):
    rev=subprocess.check_output(['git','rev-parse',TAG+'^{}'],cwd=ROOT,text=True).strip()
    if rev!=REV or hashlib.sha256(baseline.read_bytes()).hexdigest()!=G4:
        raise ValueError('Incorrect frozen G4')
    assert len(set(TRAIN+TEST))==23
    assert not any(540000000<=s<540010000 for s in TRAIN+TEST)
    for root in (ROOT/'experiments',HERE.parent/'evidence',HERE.parent/'g4'/'evidence'):
        for filename in root.rglob('schedule.json'):
            data=filename.read_text()
            assert not any(str(s) in data for s in TRAIN+TEST),filename


def play(folder,baseline,candidate,training=False):
    check(baseline)
    seeds=TRAIN if training else TEST
    spec=dict(candidate=dict(sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
              bytes=candidate.stat().st_size),baseline=G4,revision=REV,tag=TAG,seeds=seeds,
              training=training,criterion=None if training else BAR)
    schedule=folder/'schedule.json'
    if schedule.exists() and json.loads(schedule.read_text())!=spec:
        raise ValueError('Frozen schedule mismatch')
    schedule.write_text(json.dumps(spec,indent=2)+'\n')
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
    play(d,Path(sys.argv[2]),d/'Genesis-G5.py')

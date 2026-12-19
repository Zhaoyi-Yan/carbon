"""Predeclare seeds and promotion thresholds. No mid-batch win-rate checks."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from common import HERE, ROOT, BASE, source
from bundle import build, TAG, REV
from batch import main as paired

STAGE1=[1429760352,719192231,530462844,2031314181,1721496507,340941108,963473692,1825240052]
CONFIRM=[549218762,1022613231,865906394,887097771,1660650271,1136094053,
         1605837116,620734801,489897149,1638823501,2100914673,18895841]


def passed(result):
    rows=result['rows']
    ok=result['summary']
    if ok['excluded'] or ok['games']!=len(rows):
        return False
    return (ok['wins']*3>=2*len(rows) and ok['positive_pairs']*8>=3*len(rows)
            and ok['mean_margin']>0 and all(sum(g['margin']>0 for g in rows
            if g['seat']==s)>len(rows)/4 for s in (0,1))
            and not any(g['players'][g['seat']]['slow_steps'] for g in rows))


def prepare(folder,baseline):
    got=subprocess.check_output(['git','rev-parse',TAG+'^{}'],cwd=ROOT,text=True).strip()
    if got!=REV:
        raise ValueError('frozen tag mismatch')
    candidate=build(folder,baseline,folder/'Genesis-G4.py')
    seeds=STAGE1+CONFIRM
    assert len(set(seeds))==len(seeds)
    before=list((ROOT/'experiments').rglob('*.json'))+list((HERE.parent/'evidence').rglob('*.json'))
    for path in before:
        if path.name not in ('schedule.json','results.json','kernel.json'):
            continue
        text=path.read_text()
        assert not any(str(s) in text for s in seeds),path
    schedule=dict(candidate=candidate,baseline_tag=TAG,baseline=BASE,revision=REV,
                  seeds=STAGE1,holdout=CONFIRM,protocol='paired-v1',
                  threshold='all paired, >= 2/3 wins, > 50% on each seat, >= 75% positive map pairs, positive mean, no candidate slow turns')
    path=folder/'schedule.json'
    if path.exists() and json.loads(path.read_text())!=schedule:
        raise RuntimeError('Use a fresh directory for changed settings')
    path.write_text(json.dumps(schedule,indent=2)+'\n')
    return schedule


def run(folder,baseline):
    schedule=prepare(folder,baseline)
    paired(folder,baseline,STAGE1,'Genesis-G4.py')
    if passed(json.loads((folder/'results.json').read_text())):
        confirmation=folder/'confirm'
        confirmation.mkdir(exist_ok=True)
        (confirmation/'Genesis-G4.py').write_bytes((folder/'Genesis-G4.py').read_bytes())
        schedule['seeds']=CONFIRM
        (confirmation/'schedule.json').write_text(json.dumps(schedule,indent=2)+'\n')
        paired(confirmation,baseline,CONFIRM,'Genesis-G4.py')


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))

"""Blind local swap test. Only analyze after the arena command returns."""
from pathlib import Path
import subprocess
import gzip
import sys
import json
import hashlib
from build import BASE, SEEDS, HERE
sys.path.append(str(HERE.parent/'experiments/carbon-rebuild'))
from evaluate import report


def main(path,baseline,seeds=SEEDS,name='Genesis-G2.py'):
    candidate=path/name
    schedule=json.loads((path/'schedule.json').read_text())
    assert schedule['seeds']==seeds and schedule['baseline']==BASE
    assert hashlib.sha256(baseline.read_bytes()).hexdigest()==BASE
    digest=hashlib.sha256(candidate.read_bytes()).hexdigest()
    assert schedule['candidate']['sha256']==digest
    output=path/'arena.jsonl'
    if not output.exists():
        with (path/'arena.log').open('w') as f:
            subprocess.run([sys.executable,str(HERE.parent/'scripts/selfplay.py'),
                            '--candidate',str(candidate),'--baseline',str(baseline),
                            '--seeds',*map(str,seeds),'--jobs','4','--record-actions','--output',str(output)],
                           check=True,stdout=f,stderr=subprocess.STDOUT)
    records=output.read_bytes()
    res=report(records,digest,BASE,seeds)
    (path/'results.json').write_text(json.dumps(res,indent=2)+'\n')
    (path/'actions.jsonl.gz').write_bytes(gzip.compress(records,mtime=0))
    print(res['summary'])
    for r in res['rows']:
        print(r['seed'],r['seat'],r['turns'],r.get('margin'),r['status'])


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))

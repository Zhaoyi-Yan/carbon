"""Freeze maps once. Run all variants without reading, selecting or publishing partial scores."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from study import HERE, V2_SHA, layout, save
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
import benchmark

benchmark.configure_engine()

BATCHES={'risk':'risk','block':'block','guard':'guard','joint':'Orbit-V3','final':'Orbit-V3'}


def maps():
    seen={m['layout'] for m in json.loads((HERE/'manifest.json').read_text())}
    seen.update(m['layout'] for m in json.loads((HERE.parent/'orbit-v2'/'schedule.json').read_text()))
    for name in ('public','screen','holdout'):
        doc=json.loads((HERE.parent/'carbon-rebuild'/f'{name}.json').read_text())
        seen.update(g['layout_sha256'] for g in doc['rows']+doc.get('unpaired_excluded',[]))
    panels={}
    for group,count in [('split',3),('final',20)]:
        panel=[]
        for idx in range(count):
            key=f'orbit-v3/transport/{group}/{idx}/20261219'
            seed=int(sha256(key.encode()).hexdigest()[:8],16)%2_000_000_000
            state,_=benchmark.new_game(seed,300)
            image=layout(state[0].observation)
            assert image not in seen
            seen.add(image)
            panel.append(dict(seed=seed,layout=image))
        panels[group]=panel
    return panels


def run(work, resume=False):
    panels=json.loads((HERE/'schedule.json').read_text())
    assert panels==maps()
    info=json.loads((HERE/'artifacts.json').read_text())
    assert info['Orbit-V2']['sha256']==V2_SHA
    for name,spec in info.items():
        assert sha256((work/(name+'.py')).read_bytes()).hexdigest()==spec['sha256']
    status={}
    for label,name in BATCHES.items():
        group=panels['final' if label=='final' else 'split']
        path=work/(label+'.jsonl')
        if path.exists() and resume:
            # Resume only at batch boundaries. Inspect identities, never progress scores.
            by_seed={r['seed']:r['layout'] for r in group}
            keys=set()
            for line in path.read_bytes().splitlines():
                rec=json.loads(line)
                seat=tuple(p['sha256'] for p in rec['players'])
                assert set(seat)=={V2_SHA,info[name]['sha256']}
                assert by_seed[rec['seed']]==rec['layout_sha256']
                identity=(rec['seed'],seat.index(info[name]['sha256']))
                assert identity not in keys
                keys.add(identity)
            if len(keys)==2*len(group):
                status[label]=0
                continue
            if not keys:
                path.rename(work/(label+'.interrupted-empty'))
        if path.exists():
            raise FileExistsError(path)
        cmd=[sys.executable,str(ROOT/'scripts'/'selfplay.py'),'--candidate',str(work/(name+'.py')),
             '--baseline',str(work/'Orbit-V2.py'),'--jobs','6','--seeds',*[str(r['seed']) for r in group],
             '--record-actions','--output',str(path)]
        with (work/(label+'.log')).open('w') as log:
            code=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT).returncode
        status[label]=code
    (work/'completed.json').write_text(json.dumps(status))
    return max(status.values())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--freeze',action='store_true')
    p.add_argument('--resume',action='store_true',help='skip complete panels following an interruption')
    a=p.parse_args()
    if a.freeze:
        save('schedule.json',maps())
    else:
        sys.exit(run(a.work.resolve(),a.resume))

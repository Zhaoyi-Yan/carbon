"""Use the existing paired referee harness, with separate files and newly drawn maps."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'warm-v10'))
import duel
from benchmark import configure_engine, new_game

def main(work):
    configure_engine()
    base=work/'v10.py'
    candidate=HERE/'submission.py'
    tournament=work/'hunter'
    tournament.mkdir(exist_ok=True)
    p=json.loads((HERE/'protocol.json').read_text())
    digest=hashlib.sha256(candidate.read_bytes()).hexdigest()
    assert digest==p['candidate_sha256'] and hashlib.sha256(base.read_bytes()).hexdigest()==duel.DIGEST
    layout_for=duel.load_layout_id()
    seen={row['layout'] for row in duel.read(HERE.parent/'splits.json')}
    seen.update(duel.read(HERE.parent/'vs-v10/protocol.json')['canonical_layouts'])
    prior=duel.read(HERE.parent/'warm-v10/protocol.json')
    for seed in prior['screen']+prior['confirmation']:
        seen.add(layout_for(new_game(seed,300)[0][0].observation))
    layouts={}
    for seed in p['screen']+p['confirmation']:
        key=layout_for(new_game(seed,300)[0][0].observation)
        assert key not in seen
        seen.add(key)
        layouts[seed]=key
    duel.HERE=HERE
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    env.pop('CARBON_DEBUG',None)
    out=dict(baseline_sha256=duel.DIGEST,candidate_sha256=digest)
    for stage in ('screen','confirmation'):
        out[stage]=duel.phase(stage,p[stage],tournament,candidate,base,digest,layouts,env)
        (HERE/'duels.json').write_text(json.dumps(out,indent=2)+'\n')
        if not out[stage]['passed']:break

if __name__=='__main__':
    main(Path(sys.argv[1]))

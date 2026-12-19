"""One fixed batch of new map/side pairs. No early stopping by score."""
from hashlib import sha256
from pathlib import Path
import json
import sys

from dataset import HERE
from review import layout
sys.path.insert(0,str(HERE.parents[1]))
import benchmark

benchmark.configure_engine()
past={r['layout'] for r in json.loads((HERE/'manifest.json').read_text())}
for name in ['screen','public','holdout']:
    prior=json.loads((HERE.parent/'carbon-rebuild'/f'{name}.json').read_text())
    past.update(r['layout_sha256'] for r in prior['rows']+prior.get('unpaired_excluded',[]))
schedule=[]
for i in range(20):
    seed=int.from_bytes(sha256(f'OrbitV2/multihorizon/20261219/{i}'.encode()).digest()[:4],'big') % 2_000_000_000
    state,env=benchmark.new_game(seed,300)
    key=layout(state[0].observation)
    assert key not in past
    past.add(key)
    schedule.append(dict(seed=seed,layout=key))
(HERE/'schedule.json').write_text(json.dumps(schedule,indent=2)+'\n')
print(' '.join(str(d['seed']) for d in schedule))

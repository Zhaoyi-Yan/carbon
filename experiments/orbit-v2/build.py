"""Generate a single-file candidate without changing the frozen policy or action search."""
import argparse
import base64
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from dataset import ORBIT, HERE


def build(source):
    if sha256(source).hexdigest() != ORBIT:
        raise ValueError('incorrect Orbit file')
    old=source.decode('utf-8')
    with np.load(HERE/'value.npz',allow_pickle=False) as f:
        params=[f[f'arr_{i}'].astype('<f4') for i in range(len(f.files))]
    assert len(params)==18 and all(np.isfinite(a).all() for a in params)
    alpha=json.loads((HERE/'fit.json').read_text())['alpha']
    pieces=['# yan-QQ-Orbit-V2. Frozen Orbit with a retrained multi-horizon value ensemble.',
            '# Public Carbon League replays via JUZI1/carbon-league-replays, 14bc695f8f08.',
            '# Original policy and Kailang attribution follow. No changes to action priors.']
    code=['_V2_ALPHA = '+repr(alpha), '_V2_PARAMS = (']
    for i in range(0,len(params),6):
        code.append('    (')
        for v in params[i:i+6]:
            payload=base64.b85encode(v.tobytes())
            code.append(f"        np.frombuffer(base64.b85decode({payload!r}),dtype='<f4').reshape({v.shape}),")
        code.append('    ),')
    code.append(')')
    code.extend((HERE/path).read_text() for path in ('features.py','critic.py'))
    marker='def _choose(obs, opp, bel, known, logits, cfg, start):'
    scoring='[_economic(s, side, cfg) for s in states]'
    assert old.count(marker)==1 and old.count(scoring)==2
    old=old.replace(scoring,'_state_values(states, side, cfg, start)')
    pieces.append(old.replace(marker,'\n'.join(code)+'\n\n'+marker))
    data='\n'.join(pieces).encode()
    assert len(data)<=10_000_000
    compile(data,'submission.py','exec')
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.baseline.resolve()==args.output.resolve():
        parser.error('Use a separate output path')
    data=build(args.baseline.read_bytes())
    args.output.write_bytes(data)
    print(sha256(data).hexdigest(),len(data))

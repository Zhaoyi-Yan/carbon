"""Only change proposal, ranking and at-risk cargo value in Orbit-V2."""
import argparse
import base64
from hashlib import sha256
from pathlib import Path
import numpy as np
from study import HERE, V2_SHA, save

MODES={'risk':(True,False,False),'block':(False,True,False),'guard':(False,False,True),
       'Orbit-V3':(True,True,True)}


def make(raw,mode):
    if sha256(raw).hexdigest()!=V2_SHA:
        raise ValueError('Supply the frozen V2 bytes')
    src=raw.decode()
    parts=[f'_RISK, _BLOCK, _GUARD = {MODES[mode]}','_RISK_PARAMS = (']
    with np.load(HERE/'risk.npz',allow_pickle=False) as f:
        for k in range(6):
            p=f[f'arr_{k}'].astype('<f4')
            payload=base64.b85encode(p.tobytes())
            parts.append(f"    np.frombuffer(base64.b85decode({payload!r}),dtype='<f4').reshape({p.shape}),")
    parts.append(')')
    parts.extend((HERE/p).read_text() for p in ('risk.py','tactics.py'))
    for marker,replacement,count in [
        ('_paired(_state_values(states, side, cfg, start), n)',
         '_paired(_transport_values(states, side, cfg, start), n)',2),
        ('    if len(options) == 1 or _CLOCK()',
         '    bonus = _joint_options(options,board,side,mine,theirs,mv,left)\n    if len(options) == 1 or _CLOCK()',1),
        ('-score[j] - 11 * options[indices[j]][1]', '-score[j] - 11 * options[indices[j]][1] - bonus[indices[j]]',1),
        ('+ 12 * options[i][1] for val', '+ 12 * options[i][1] + bonus[i] for val',1),
        ('def _choose(obs,', '\n'.join(parts)+'\n\ndef _choose(obs,',1)]:
        if src.count(marker)!=count:
            raise ValueError('unexpected integration point')
        src=src.replace(marker,replacement)
    prefix=(f'# Orbit-V3 ({mode}) | adds trip-risk prediction, route blocking and guard proposals.\n'
            '# Public replays from JUZI1/carbon-league-replays. Frozen Orbit-V2 and upstream credits below.\n')
    data=(prefix+src).encode()
    assert len(data)<10_000_000
    compile(data,'submission.py','exec')
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    folder=p.parse_args().folder
    raw=(folder/'Orbit-V2.py').read_bytes()
    report={'Orbit-V2':dict(sha256=V2_SHA,size=len(raw))}
    for name in MODES:
        data=make(raw,name)
        (folder/(name+'.py')).write_bytes(data)
        report[name]=dict(sha256=sha256(data).hexdigest(),size=len(data))
    print(report)
    save('artifacts.json',report)

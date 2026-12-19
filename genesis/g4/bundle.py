"""Export the complete hybrid agent, preserving the embedded Orbit attribution."""
import base64
import hashlib
import json
import sys
from pathlib import Path
from common import HERE, source

TAG='carbon-baseline-yan-qq-orbit-v2'
REV='27901046df3c987846ecb6cc15c3af14a2b59dce'


def build(folder,baseline,dest):
    if dest.resolve()==Path(baseline).resolve():
        raise ValueError('Do not overwrite the frozen baseline.')
    frozen=source(baseline).decode()
    raw=(folder/'network.xz').read_bytes()
    coeff=json.loads((folder/'calibration.json').read_text())['coef']
    assert len(coeff)==16
    preface=('# Genesis G4: new global network and adaptive paired rollout search.\n'
             '# Includes the Orbit-V2 proposal policy and frozen V2-trajectory calibration.\n'
             '# G4 trained on the 14bc695f8f08 replay snapshot. Prior credits below.\n')
    # Drop the former entry point only. Decode the same bytes in aligned chunks
    # to avoid the large intermediate list built by CPython for multi-MB base85.
    frozen=frozen[:frozen.index('def agent(observation, configuration=None):')]
    expr='base64.b85decode("".join(b85_str.split()).encode("ascii"))'
    assert frozen.count(expr)==1
    frozen=frozen.replace(expr,'_g4_read(b85_str)')
    frozen=frozen.replace('def _unpack_weights(','''def _g4_read(s):
    b="".join(s.split()).encode("ascii")
    return b"".join(base64.b85decode(b[j:j+20000]) for j in range(0,len(b),20000))


def _unpack_weights(''')
    parts=[preface,frozen,(HERE/'network.py').read_text(),(HERE/'value.py').read_text(),
           '_G4=_G4Network(_g4_read("""'+base64.b85encode(raw).decode()+'"""))',
           '_G4_COEF=np.array('+repr(coeff)+',dtype=float)',
           '_G4.forward_batch(np.zeros((8,56,SIZE,SIZE),np.float32))',
           (HERE/'planner.py').read_text()]
    data=('\n'.join(parts)).encode()
    compile(data,str(dest),'exec')
    if len(data)>10_000_000:
        raise ValueError(f'Candidate too large: {len(data)} bytes')
    dest.write_bytes(data)
    return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


if __name__=='__main__':
    folder,baseline,dest=map(Path,sys.argv[1:])
    print(build(folder,baseline,dest))

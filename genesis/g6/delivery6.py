"""Swap the refinement network. Leave G4 search and ranking byte-identical."""
import base64
from common6 import *


def build(out,baseline,dest):
    check(baseline)
    if dest.resolve()==baseline.resolve():
        raise ValueError('Baseline is immutable')
    raw=(out/'network.xz').read_bytes()
    assert digest(out/'network.xz')==json.loads((out/'transport.json').read_text())['network']
    src=baseline.read_text()
    original=(PREV/'evidence/network.xz').read_bytes()
    encode=lambda x:base64.b85encode(x).decode()
    old=encode(original)
    assert src.count(old)==1
    src=('# Genesis G6. Top-ten replay fine-tuning of the G4 policy and value heads.\n'
         '# Snapshots 14bc695f8f08 and 479b1112e118. Retains G4 ranking and search.\n'
         +src.replace(old,encode(raw)))
    payload=src.encode()
    if len(payload)>=10_000_000:
        raise ValueError('Single file exceeds byte limit')
    compile(payload,str(dest),'exec')
    dest.write_bytes(payload)
    return dict(bytes=len(payload),sha256=digest(dest))


if __name__=='__main__':
    print(build(*map(Path,sys.argv[1:])))

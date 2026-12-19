"""Also check recorded public frames. Keep independent observations out of policy code."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from simulator import pack, orders, Kernel
from check import compare, ROOT


def verify(folder, out):
    engine=Kernel(out)
    rows=json.loads((ROOT/'experiments/orbit-v2/manifest.json').read_text())
    results=[]
    for row in rows:
        if not any(row['ranks']) or row['split']=='orbit':
            continue
        raw=(folder/row['file']).read_bytes()
        assert sha256(raw).hexdigest()==row['sha256']
        frames=json.loads(gzip.decompress(raw))['steps']
        prev=frames[0][0]['observation']
        state=pack(prev['players'],prev['full_carbon'],0)
        for t,frame in enumerate(frames[1:],1):
            act=[p['action'] or {} for p in frame]
            engine.advance(state,orders(prev['players'],act))
            obs=frame[0]['observation']
            ref=pack(obs['players'],obs['full_carbon'],t)
            ref['done']=sum(1<<s for s,p in enumerate(obs['players']) if not p[2] and not p[3] and p[0]<30)
            error=compare(state[0],ref[0])
            if error:
                raise RuntimeError(row['file'],t,error)
            prev=obs
        results.append(dict(file=row['file'],steps=len(frames)-1))
    summary=dict(games=len(results),transitions=sum(r['steps'] for r in results))
    (out/'public_check.json').write_text(json.dumps(dict(**summary,records=results),indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    verify(Path(sys.argv[1]),Path(sys.argv[2]))

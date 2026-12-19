"""Fresh-map replication for both the frozen G2 and the route search."""
import hashlib
import json
from pathlib import Path
import sys
from build import BASE, HERE, build
from batch import main

NEW=[1736624009,1136401917,213309106,922023864]


def prepare(src,variant):
    path=src/variant
    path.mkdir(exist_ok=True)
    plan=json.loads((src/'schedule.json').read_text())
    plan.update(seeds=NEW,variant=variant)
    if variant=='replication':
        result=build(src,path/'Genesis-G2.py')
        assert result['sha256']==plan['candidate']['sha256']
    else:
        from export_escape import export
        plan['candidate']=export(src,path/'Genesis-G3.py')
    (path/'schedule.json').write_text(json.dumps(plan,indent=2)+'\n')
    return path


if __name__=='__main__':
    assert sys.argv[3] in ('replication','escape')
    folder=prepare(Path(sys.argv[1]),sys.argv[3])
    main(folder,Path(sys.argv[2]),NEW,'Genesis-G3.py' if sys.argv[3]=='escape' else 'Genesis-G2.py')

"""An isolated recovery fix on the G3 export. Run on the same diagnostic seeds."""
import hashlib
import json
from pathlib import Path
import sys
from build import HERE
from batch import main
from holdout import NEW


def export_recovery(parent,out):
    code=parent.read_text()
    helper=(HERE/'recover.py').read_text()
    marker='def agent(observation, configuration):'
    code=code.replace(marker,helper[helper.index('def recover('):]+'\n\n'+marker)
    old="return commands(observation['players'][s],plans[pick])"
    assert code.count(old)==1
    code=code.replace(old,"return recover(observation, configuration, commands(observation['players'][s],plans[pick]))")
    raw=code.replace('# Genesis G3,','# Genesis G3R,',1).encode()
    compile(raw,str(out),'exec')
    assert len(raw)<=10_000_000
    out.write_bytes(raw)
    return dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def prepare(folder):
    dest=folder/'recovery'
    dest.mkdir(exist_ok=True)
    parent=folder/'escape'/'Genesis-G3.py'
    plan=json.loads((parent.parent/'schedule.json').read_text())
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==plan['candidate']['sha256']
    plan['variant']='recovery'
    plan['candidate'].update(export_recovery(parent,dest/'Genesis-G3R.py'))
    (dest/'schedule.json').write_text(json.dumps(plan,indent=2)+'\n')
    return dest


if __name__=='__main__':
    main(prepare(Path(sys.argv[1])),Path(sys.argv[2]),NEW,'Genesis-G3R.py')

"""Preserve the G2 bundle exactly, then insert the sole search change for G3."""
import hashlib
import json
from build import HERE


def export(folder,path):
    parent=folder/'Genesis-G2.py'
    details=json.loads((folder/'schedule.json').read_text())['candidate']
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==details['sha256']
    source=parent.read_text()
    patch=(HERE/'escape.py').read_text()
    patch=patch[patch.index('def escape_costs'):]
    marker='def agent(observation, configuration):'
    assert source.count(marker)==1 and source.count('=proposals(NET,')==1
    source=source.replace('# Genesis G2,','# Genesis G3,',1).replace(marker,patch+'\n\n'+marker)
    source=source.replace('=proposals(NET,','=guarded_proposals(NET,')
    compile(source,str(path),'exec')
    raw=source.encode()
    assert len(raw)<=10_000_000
    path.write_bytes(raw)
    return dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),budget=details['budget'])

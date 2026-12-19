"""Rebuild all measured standalone agents into an output directory."""
from pathlib import Path
import json
import sys
from build import HERE, build
from export_escape import export
from rescue import export_recovery


def export_all(dest):
    src=HERE/'evidence'
    dest.mkdir(exist_ok=True,parents=True)
    for name in ('Genesis-G2.py','Genesis-G3.py','Genesis-G3R.py','schedule.json'):
        if (dest/name).exists():
            raise FileExistsError(f'Use a fresh output directory: {dest/name}')
    g2=build(src,dest/'Genesis-G2.py')
    (dest/'schedule.json').write_bytes((src/'schedule.json').read_bytes())
    g3=export(dest,dest/'Genesis-G3.py')
    g3r=export_recovery(dest/'Genesis-G3.py',dest/'Genesis-G3R.py')
    for version,folder,data in (('G2',src,g2),('G3',src/'escape',g3),('G3R',src/'recovery',g3r)):
        expected=json.loads((folder/'schedule.json').read_text())['candidate']
        assert data['sha256']==expected['sha256'] and data['bytes']==expected['bytes']
        print(version,data['sha256'],data['bytes'])


if __name__=='__main__':
    export_all(Path(sys.argv[1]))

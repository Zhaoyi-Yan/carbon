"""Rebuild both candidates and replay every local game in the recorded comparison."""
import gzip
import json
from pathlib import Path
import tempfile
from build import BASE, HERE, SEEDS, build
from batch import report
from export_escape import export
from holdout import NEW
from rescue import export_recovery
from recovery_check import check as audit_recovery

EVIDENCE=HERE/'evidence'


def checked(folder,baseline,expected,seeds):
    plan=json.loads((folder/'schedule.json').read_text())
    assert plan['baseline']==baseline and plan['seeds']==seeds
    assert plan['candidate']['sha256']==expected
    raw=gzip.decompress((folder/'actions.jsonl.gz').read_bytes())
    rebuilt=report(raw,expected,baseline,seeds)
    assert json.loads(json.dumps(rebuilt))==json.loads((folder/'results.json').read_text())
    print(folder.name,rebuilt['summary'])


def verify():
    with tempfile.TemporaryDirectory() as folder:
        tmp=Path(folder)
        g2=build(EVIDENCE,tmp/'Genesis-G2.py')
        (tmp/'schedule.json').write_bytes((EVIDENCE/'schedule.json').read_bytes())
        g3=export(tmp,tmp/'Genesis-G3.py')
        checked(EVIDENCE,BASE,g2['sha256'],SEEDS)
        checked(EVIDENCE/'replication',BASE,g2['sha256'],NEW)
        checked(EVIDENCE/'escape',BASE,g3['sha256'],NEW)
        g3r=export_recovery(tmp/'Genesis-G3.py',tmp/'Genesis-G3R.py')
        checked(EVIDENCE/'recovery',BASE,g3r['sha256'],NEW)
        audit=json.loads((EVIDENCE/'recovery'/'audit.json').read_text())
        for variant in ('escape','recovery'):
            assert audit_recovery(EVIDENCE/variant)==audit[variant]
        assert not set(NEW)&set(SEEDS)
        holdout=[json.loads((EVIDENCE/d/'results.json').read_text())['rows']
                 for d in ('replication','escape')]
        for a,b in zip(*holdout):
            assert (a['seed'],a['seat'],a['layout_sha256'])==(b['seed'],b['seat'],b['layout_sha256'])
        for path in EVIDENCE.rglob('*.json'):
            assert '/Users/' not in path.read_text(),path


if __name__=='__main__':
    verify()

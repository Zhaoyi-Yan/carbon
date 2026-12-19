"""Verify the final PPO update from archived interaction rewards, not teacher labels."""
from pathlib import Path
import gzip
import json
import shutil
import tempfile
import sys
import hashlib
from duel import adapt
from export import bundle
import numpy as np


def verify(data):
    prior=json.loads((data/'self.json').read_text())
    after=json.loads((data/'adapt.json').read_text())
    for name,expected in [('random',prior['initial']),('self',prior['sha256']),('policy',after['sha256'])]:
        assert hashlib.sha256((data/(name+'.npz')).read_bytes()).hexdigest()==expected
    rows=[json.loads(raw) for raw in gzip.open(data/'duel'/'actions.jsonl.gz')]
    rows.sort(key=lambda g:(g['seed'],g['players'][0]['sha256']))
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        shutil.copyfile(data/'self.npz',out/'self.npz')
        adapt(out,rows)
        with np.load(data/'policy.npz') as original,np.load(out/'policy.npz') as new:
            assert set(original.files)==set(new.files)
            for key in original.files:
                np.testing.assert_allclose(original[key],new[key],atol=.00001,rtol=.00001)
        result=bundle(data/'policy.npz',out/'Genesis-G5.py')
        assert result==json.loads((data/'schedule.json').read_text())['candidate']
        print('Verified PPO update and exported policy',result)


if __name__=='__main__':
    verify(Path(sys.argv[1]))

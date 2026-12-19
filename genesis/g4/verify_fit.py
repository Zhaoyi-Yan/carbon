"""Verify frozen action-label data, the fitted weights, and the actual exported valuation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import json
import shutil
import sys

import numpy as np
from common import HERE
from calibrate import main
from bundle import build


def verify(folder,baseline):
    report=json.loads((folder/'calibration.json').read_bytes())
    with TemporaryDirectory() as tmp:
        scratch=Path(tmp)
        for name in ('v2-forks.jsonl.gz','network.xz'):
            shutil.copyfile(folder/name,scratch/name)
        main(scratch,baseline)
        actual=json.loads((scratch/'calibration.json').read_bytes())
        assert actual['counts']==report['counts']
        np.testing.assert_allclose(actual['coef'],report['coef'],rtol=.0001,atol=.00001)
        compiled=build(folder,baseline,scratch/'Genesis-G4.py')
        assert compiled==json.loads((folder/'schedule.json').read_bytes())['candidate']
        test=[json.loads(b) for b in gzip.open(folder/'features.jsonl.gz')]
        for left,b in zip(test,gzip.open(scratch/'features.jsonl.gz'),strict=True):
            right=json.loads(b)
            for k in ('layout','seat','step','split','depth','seed','cash'):
                assert left[k]==right[k]
            np.testing.assert_allclose(left['x'],right['x'],atol=.02,rtol=.0001)
        for split in ('train','valid','test'):
            print(split,len({v['layout'] for v in test if v['split']==split}))
        assert len(test)==sum(report['counts'].values())*5
        print(compiled)


if __name__=='__main__':
    verify(Path(sys.argv[1]),Path(sys.argv[2]))

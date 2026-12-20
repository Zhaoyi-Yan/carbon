from pathlib import Path
import sys
HERE11=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE11.parent/'g10'))
from common10 import *
TEN=HERE11.parent/'g10'/'evidence'
EIGHT=HERE11.parent/'g8'/'evidence'

def lock(paths):
    for p,(n,(tag,rev)) in zip(paths,TAGS.items(),strict=True):
        assert digest(p)==HASH[n]
        assert subprocess.check_output(['git','rev-parse',tag+'^{}'],text=True,cwd=ROOT).strip()==rev

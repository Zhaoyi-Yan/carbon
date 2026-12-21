from pathlib import Path
import sys
HERE_X=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE_X.parent/'g6'))
from common6 import G4, TAG, REV, BASE, check, digest, write, ROOT, benchmark, PREV, runtime
import hashlib, json, random, gzip, os

ARCH={'X1':(64,6),'X2':(64,6),'X3':(96,9)}
def read(f):
    return json.loads(f.read_bytes())

def locked(path,obj):
    if path.exists():
        assert read(path)==json.loads(json.dumps(obj)),path
    else:
        write(path,obj)

def layout(ob):
    key=[15,ob['full_carbon'],[sorted(p[1].values()) for p in ob['players']]]
    return hashlib.sha256(json.dumps(key,separators=(',',':')).encode()).hexdigest()

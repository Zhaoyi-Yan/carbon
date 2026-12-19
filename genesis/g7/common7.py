"""Frozen G6 bridge, shared split and arena checks."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PRIOR=HERE.parent/'g6'/'evidence'
sys.path.insert(1,str(ROOT))
import benchmark
benchmark.limit_math_threads()
benchmark.configure_engine()

TAG='carbon-baseline-genesis-g6'
REV='e1dbc248df4a0df47fa309ace02890e00df1cfc2'
G6='694c67b227cf9ad027d376eb6778203d8f33f88e4c6e97844ec3a49723bff075'
SPLITS=('train','valid','test')


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def frozen(path):
    rev=subprocess.check_output(['git','rev-parse',TAG+'^{}'],cwd=ROOT,text=True).strip()
    if rev!=REV or digest(path)!=G6:
        raise ValueError('Expected the frozen Genesis G6')


def load_agent(path):
    frozen(path)
    return benchmark.load_strategy('g6_frozen',path,source=path.read_bytes())


def write(path,record):
    path.write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

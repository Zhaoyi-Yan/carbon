"""Pinned G4/V2 and offline interpreter for the Genesis G6 experiment."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'g4'
sys.path.insert(1,str(PREV))
from common import ROOT, BASE, benchmark, history, runtime
from zerosum_env.envs.carbon import carbon, idgen

TAG='carbon-baseline-genesis-g4'
REV='c7f76304c55af528f0f4fc9d846d19ad00cca354'
G4='3c30a01c041f4ebd1bcb856199f1c0c9b112926128424d236ba2686ac56ddd8d'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(path):
    if digest(path)!=G4 or subprocess.check_output(
        ['git','rev-parse',TAG+'^{}'],cwd=ROOT,text=True).strip()!=REV:
        raise ValueError('Wrong G4 baseline or tag')


def frozen(path):
    check(path)
    path=Path(path)
    return benchmark.load_strategy('frozen_g4',path,source=path.read_bytes())


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

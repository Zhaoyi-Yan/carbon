"""Training helpers for the frozen, locally deployed Orbit-V2."""
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent),str(ROOT)]
from build import BASE
import benchmark
benchmark.limit_math_threads()
benchmark.configure_engine()


def source(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE:
        raise ValueError('Expected the exact Orbit-V2 submission')
    return raw


def runtime(path):
    return benchmark.load_strategy('g4_teacher', Path(path), source=source(path))


def history(v, players, seat):
    return v.BeliefTracker(seat,[q for p in players for q in p[1].values()]), v.HistoryTracker()

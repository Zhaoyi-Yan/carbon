"""Use the original G7 training split, G7 parent and frozen G6 opponent."""
from pathlib import Path
import sys
HERE8=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE8.parent/'g7'))
from common7 import *

ARCH=HERE8.parent/'g7'/'evidence'
G7='725094d4b6ed4079ce7c95d516ae263045f99ebef6604d5f556ad7eacc665b7b'
MODES=('parent','risk','routes','both')


def parent(path):
    if digest(path)!=G7:
        raise ValueError('Expected original G7')

"""Shared baseline and ablation protocol."""
from pathlib import Path
import sys
HERE9=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE9.parent/'g7'))
from common7 import *

MODES=('G6','candidates','transport','docking','value','combined')
ARCH=HERE9.parent/'g8'/'evidence'


def flags(mode):
    assert mode in MODES
    return tuple(mode in (name,'combined') for name in MODES[1:5])


def name(mode):
    return 'Genesis-G9'+('' if mode=='combined' else '-'+mode)+'.py'

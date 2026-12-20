from pathlib import Path
import sys
HERE13=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE13.parent/'g12'))
from common12 import *

E12=HERE12/'evidence'
REF12=E12/'actions.jsonl.gz'
V12='bfc3ecb690dd8114b794211471e35a09c4d481c7cb76d252cca009cd771704b8'
REV12='cfb8873f694b62b6ae66cd288614772768eda473'
CASE=856971161
STARTS=(47,58,63,66,80,100)
DEF=('original','reserve','light','escape','defense')
ARMS=('original','defense','attack','joint')
OPTIONS={'original':0,'reserve':1,'light':2,'escape':4,'defense':7,'attack':8,'joint':15}
SEEDS13=random.Random(130681121).sample(range(100_000_000,2_100_000_000),20)


def use_guard(folder):
    # Development gate, never use the new arena outcomes to select a variant.
    raw=json.loads((folder/'ablation.json').read_bytes())
    checked=json.loads((folder/'guarded-ablation.json').read_bytes())
    return (checked['attack']['attack']['affected']>0 and
            checked['attack']['attack']['margin24']>=raw['attack']['attack']['margin24'] and
            checked['all']['joint']['margin24']>=raw['all']['joint']['margin24'])

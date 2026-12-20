from pathlib import Path
import sys
HERE12=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE12.parent/'g11'))
from common11 import *
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from zerosum_env.envs.carbon import carbon,idgen

PRE=HERE11/'evidence'
SOURCE=PRE/'actions.jsonl.gz'
ROUTES=HERE12/'routes.py'
MODES=('original','direct','detour','clear')
GAMES=20
LENGTH=20
PROBE=3
OPEN_SEEDS=random.Random(122015445).sample(range(100_000_000,2_100_000_000),12)
FORMAL=random.Random(127485364).sample(range(100_000_000,2_100_000_000),GAMES)
assert not set(OPEN_SEEDS)&set(FORMAL)


def diagnostic(path,sha,tag,extra=''):
    assert digest(path)==sha
    src=path.read_text()
    for a,b in [('while depth < min(left, 6)','while depth < min(left, 3)'),
                ('while depth<min(left,9)','while depth<min(left,5)')]:
        assert src.count(a)==1
        src=src.replace(a,b)
    v=benchmark.load_strategy(tag,path,source=(src+'\n'+extra).encode())
    v._CLOCK=lambda:0.
    return v


def advance(st,env,orders):
    for s,a in enumerate(orders):
        benchmark.validate_actions(a,st[0].observation.players[s])
        st[s].action=a
    carbon.compute_next_board(st,env)
    return [p[0] for p in st[0].observation.players]


def payments(players,orders,v):
    bank=[0.,0.]
    owners={q:s for s,team in enumerate(players) for q in team[1].values()}
    for s,team in enumerate(players):
        for w,(p,c,k) in team[2].items():
            if c>0:
                q=v.move_pos(p,v.ACT_TO_IDX[orders[s].get(w)])
                if q in owners:bank[owners[q]]+=c
    return bank


def diff(pair,s):
    return round(float(pair[s]-pair[1-s]),3)

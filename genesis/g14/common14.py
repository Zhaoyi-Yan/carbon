from pathlib import Path
import sys
HERE14=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE14.parent/'g13'))
from common13 import *
from tempfile import TemporaryDirectory
from statistics import mean,median
from collections import Counter,defaultdict

E13=HERE13/'evidence'
V13='6c549c24a3172ce9242cea6729ba421f458e60ed3aa29a895ec4687666eb006d'
ARMS14=('G13','G12','fixed_score','free_pruning','core','unified')
MAPS14=random.Random(142631079).sample(range(100_000_000,2_100_000_000),20)
PANEL=('liquidity','transport','pressure','ordinary')
HORIZON=40
RULE=('Select unified if its paired 40-step cash-margin delta against core is positive, '
      'net deliveries delta is nonnegative and it improves more maps than it worsens. '
      'Otherwise use core. Exclude the four correlated crisis roots.')

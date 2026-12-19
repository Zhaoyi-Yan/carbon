"""Offline wrapper for the verified game transition kernel and masked self-play."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE.parent),str(ROOT)]
import benchmark
benchmark.limit_math_threads()
benchmark.configure_engine()
import numpy as np
from simulator import Kernel, pack
from core import twin, visible


def make(seeds):
    boards=[]
    for seed in seeds:
        st,_=benchmark.new_game(int(seed),300)
        ob=st[0].observation
        boards.append(pack(ob.players,ob.full_carbon,0))
    return np.concatenate(boards)


def public(states):
    units=states['unit']
    alive=np.arange(10)<states['count'][:,:,None]
    q=(units[:,:,:,0]*alive).astype(np.int16)
    k=((units[:,:,:,1]+1)*alive).astype(np.int16)
    load=(units[:,:,:,2]*alive).astype('f')
    trees=np.zeros((len(states),225),np.int16)
    i,j=np.nonzero(np.arange(245)<states['nt'][:,None])
    trees[i,states['tree'][i,j,0].astype(int)]=states['tree'][i,j,1]
    return q,k,load,states['base'].astype(np.int16),states['cash'].copy(),trees


def observe_batch(states,board):
    # Full maps stay behind the observation boundary, just as in the arena.
    visibility=visible(board)
    return np.where(visibility,np.tile(states['carbon'],(2,1)),0.).astype('f')

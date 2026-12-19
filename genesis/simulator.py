"""Batch interface. Worker slots are in observation order, not sorted by position."""
import ctypes as ct
from pathlib import Path
import numpy as np

STATE = np.dtype([('turn', 'd'), ('done','d'), ('cash', 'd', 2), ('base', 'd', (2,2)),
                  ('count', 'd', 2), ('unit','d',(2,10,3)), ('nt','d'),
                  ('tree','d',(245,2)), ('carbon','d',225)])
MOVES = ('', 'UP', 'RIGHT', 'DOWN', 'LEFT')
HIRES = ('', 'RECCOLLECTOR', 'RECPLANTER')


def pack(players, full, t):
    state = np.zeros(1, dtype=STATE)
    b = state[0]
    b['turn'], b['carbon'] = t, full
    nt = 0
    for s, (cash, bases, workers, trees) in enumerate(players):
        b['cash'][s] = cash
        b['base'][s] = list(bases.values())
        b['count'][s] = len(workers)
        for j, (q, c, kind) in enumerate(workers.values()):
            b['unit'][s, j] = q, kind=='PLANTER', c
        for q, age in trees.values():
            b['tree'][nt] = q, age*(1-2*s)
            nt += 1
    b['nt'] = nt
    return state


def orders(players, actions):
    a = np.zeros((1,2,12), np.int8)
    for s, (_, bases, workers, _) in enumerate(players):
        for j, uid in enumerate(workers):
            a[0,s,j] = MOVES.index(actions[s].get(uid,''))
        for j, uid in enumerate(bases):
            a[0,s,10+j] = HIRES.index(actions[s].get(uid,''))
    return a


class Kernel:
    def __init__(self, folder):
        self.lib = ct.CDLL(str((Path(folder)/'kernel.so').resolve()))
        assert self.lib.state_size() == STATE.itemsize
        self.lib.advance.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
        self.lib.advance.restype = None

    def advance(self, states, actions):
        if (states.ndim!=1 or states.dtype!=STATE or not states.flags.c_contiguous or
                not states.flags.writeable or actions.shape!=(len(states),2,12) or
                actions.dtype!=np.int8 or not actions.flags.c_contiguous):
            raise ValueError('invalid state/action buffer')
        if actions.size and (actions.min()<0 or actions.max()>4 or actions[:,:,10:].max()>2):
            raise ValueError('invalid move or hire')
        self.lib.advance(states.ctypes.data, actions.ctypes.data, len(states))

    def forks(self, root, actions, seeds):
        if (root.dtype!=STATE or root.shape!=(1,) or actions.shape!=(len(seeds),2,12)
                or actions.dtype!=np.int8 or not actions.flags.c_contiguous
                or seeds.dtype!=np.uint32 or seeds.ndim!=1 or not seeds.flags.c_contiguous
                or actions.min()<0 or actions.max()>4 or actions[:,:,10:].max()>2):
            raise ValueError('invalid fork arguments')
        f = self.lib.forks
        f.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
        f.restype=None
        out=np.empty((len(seeds),2,4), dtype='float32')
        f(root.ctypes.data,actions.ctypes.data,seeds.ctypes.data,len(seeds),out.ctypes.data)
        return out

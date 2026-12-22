"""Seat-antisymmetric correction to X8's estimate of money recoverable by turn 299."""
import numpy as np


def _x9_forward(x, w):
    z = np.clip((x-w['mean'])*w['inv'], -5., 5.)
    def hidden(h,key):
        y = h @ w[key+'w'] + w[key+'b']
        return y/(1.+np.exp(np.clip(-y,-30.,30.)))
    h = hidden(z,'a')
    pair = hidden(np.concatenate((h,h[:,::-1]), axis=2),'b')
    out = (hidden(pair,'c') @ w['dw']).reshape(-1,2)
    return (out[:,0]-out[:,1])*120.


def _x9_shift(values, valid):
    # Compare only actions facing the same simultaneous response. Keep exact
    # resolution, knockouts, and columns with no alternatives untouched.
    mean = np.where(valid,values,0.).sum(0)/np.maximum(1,valid.sum(0))
    return np.where(valid,np.tanh((values-mean)/130.),0.)


def _x9_rank(bot, states, mat, pid, home, away):
    if len(mat)<2 or states[0].step>=299:
        return
    valid = (abs(mat)<8) & np.asarray([not s.done for s in states]).reshape(mat.shape)
    live = np.flatnonzero(valid)
    if not len(live):
        return
    batch = [states[j] for j in live]
    x = np.asarray([_x9_features(s) for s in batch],np.float32)
    corr = _x9_forward(x[:,::1-2*pid],_X9_WEIGHTS)
    values = np.zeros(mat.size)
    values[live] = np.asarray([bot._liquid(s,pid,home,away) for s in batch])+corr
    mat += _X9_GAIN*_x9_shift(values.reshape(mat.shape),valid)
    _X9_COUNTS[0] += len(live)

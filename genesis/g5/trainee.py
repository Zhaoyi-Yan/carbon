"""Stochastic learner for offline arena trajectories only."""
_MEM=None


def agent(observation,configuration):
    global _MEM
    t=observation['step']
    if t==0 or _MEM is None:
        _MEM=Memory(1)
    b=view_from_observation(observation)
    seen=_MEM.see(b,np.array([observation['carbon']],dtype='f'),t)
    f,p,_=encode(b,seen,t)
    a,_=select(b,p+actor(f),np.random,.78)
    _MEM.remember(b)
    return commands(observation['players'][observation['player']],a[0])

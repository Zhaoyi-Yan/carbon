"""Training-only stochastic learner, using its own independent RNG."""
_MEM=None
_RNG=None


def agent(observation,configuration):
    global _MEM
    t=observation['step']
    if t==0:
        _MEM=Memory(1)
    b=view_from_observation(observation)
    seen=_MEM.see(b,np.array([observation['carbon']],dtype='f'),t)
    f,p,g=encode(b,seen,t)
    a,_=select(b,p+actor(f,g),_RNG,.82)
    _MEM.remember(b)
    return commands(observation['players'][observation['player']],a[0])

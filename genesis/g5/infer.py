"""NumPy implementation of the learned policy and value heads."""


def _layer(x,name):
    y=x@PARAMS[name+'.weight'].T
    b=PARAMS.get(name+'.bias')
    return y if b is None else y+b


def actor(f):
    h=np.tanh(_layer(f,'actor.0'))
    h=np.tanh(_layer(h,'actor.2'))
    return 3.5*np.tanh(_layer(h,'actor.4')[...,0]/3.5)


def critic(g):
    h=np.tanh(_layer(g,'critic.0'))
    h=np.tanh(_layer(h,'critic.2'))
    return _layer(h,'critic.4')[...,0]

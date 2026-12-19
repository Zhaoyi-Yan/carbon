"""NumPy deployment of the new policy and critic. No torch dependency."""


def _layer(x,name):
    weight=PARAMS[name+'.weight']
    y=(x.reshape(-1,x.shape[-1])@weight.T).reshape(*x.shape[:-1],len(weight))
    bias=PARAMS.get(name+'.bias')
    return y if bias is None else y+bias


def actor(f,g):
    h=np.maximum(0,_layer(f,'actor.local.0'))
    h=np.maximum(0,_layer(h,'actor.local.2'))
    mask=np.ones((len(h),12),bool)
    mask[:,:10]=f[:,:10,0,:2].sum(-1)>0
    pooled=h*mask[:,:,None,None]
    norm=(5*mask.sum(1,keepdims=True)).astype('f')
    z=np.concatenate((pooled.sum((1,2))/norm,pooled.max((1,2)),g),1)
    for i in ('0','2','4','6'):
        z=np.maximum(0,_layer(z,'actor.team.'+i))
    context=np.tanh(_layer(z,'actor.team.8'))
    result=_layer(h,'actor.head')[...,0]+(h*context[:,None,None,:]).sum(-1)*.35
    return 4.*np.tanh(result/4.)


def critic(g):
    h=np.maximum(0,_layer(g,'critic.0'))
    h=np.maximum(0,_layer(h,'critic.2'))
    return _layer(h,'critic.4')[...,0]

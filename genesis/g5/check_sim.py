"""Cross-check planning from a known board against the verified training kernel."""
from environment import Kernel,public,make,observe_batch
from core import Memory,twin,encode,select,np
from simulate import advance
import sys


def check(folder):
    rng=np.random.default_rng(123)
    kernel=Kernel(folder)
    states=make(range(16))
    mem=Memory(32)
    for t in range(299):
        b=public(states)
        both=twin(b)
        h=mem.see(both,observe_batch(states,both),t)
        _,p,_=encode(both,h,t)
        orders,_=select(both,p,rng)
        acts=np.stack(np.split(orders,2),axis=1)
        mem.remember(both)
        b=list(b)
        b[2]=states['unit'][:,:,:,2]*(b[1]>0)
        new,carbon=advance(b,states['carbon'],acts)
        kernel.advance(states,acts)
        for name,x,y in zip(['pos','kind','load','homes','cash','tree','carbon'],
                             (*new,carbon),(*public(states),states['carbon'])):
            np.testing.assert_allclose(x,y,rtol=1.e-6,atol=1.e-5,err_msg=f'{t} {name}')
    print('verified',299*16,'one-step transitions')


if __name__=='__main__':
    check(sys.argv[1])

"""Numerical and bookkeeping checks for the two-stage action experiment."""
import numpy as np
from evaluate import ROOT, advantages, normalize, read_table, train, METHODS

def main():
    table=read_table(ROOT/'games.jsonl')
    a=advantages(np.array([[-1.,-1.,-1.,-1.],[1.,-1.,-1.,-1.]]),'grpo4')
    assert np.allclose(a[0],0) and np.allclose(a.mean(axis=-1),0)
    assert abs(a[1,0]-np.sqrt(3))<1e-10
    b=advantages(np.array([[1.,-1.,-1.,-1.]]),'rloo4')
    assert np.allclose(b,[2.,-2./3,-2./3,-2./3])
    z=np.array([.3,.2,.5,-.1])
    p=normalize(z)
    u=table['train'][0,0,:,0]
    exact=p*(u-u@p)
    step=1.e-5*np.eye(4)
    numeric=(normalize(z+step)@u-normalize(z-step)@u)/2.e-5
    assert np.allclose(exact,numeric,atol=1.e-9)
    for name in METHODS:
        x,_=train(table['train'],name,.3)
        assert np.allclose(x.sum(-1),1) and np.allclose(x[:,0],.25)
        assert np.array_equal(x,train(table['train'],name,.3)[0])
    print('Map, stream, prefix, reward, gradient and reproducibility checks passed')
if __name__=='__main__':main()

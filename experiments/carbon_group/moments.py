"""Exact one-update bias/variance at the starting uniform policy.
Enumerate all categorical count vectors with multinomial probabilities.
"""
from itertools import product
import math
import json
import numpy as np
from evaluate import ROOT, read_table, advantages

def moments(table,method):
    g=int(method[-1])
    m=8//g  # 2 seats * m maps * g draws = 16
    n=len(table)
    mean=np.zeros((n,2,4))
    moment=np.zeros((n,2))
    if method=='enum4':
        u=table[:,:,:,0]
        mean=(u-u.mean(-1,keepdims=True))/4
        moment=(mean**2).sum(-1)
    else:
        total=0
        for counts in product(range(g+1),repeat=4):
            if sum(counts)!=g:continue
            weight=math.factorial(g)/math.prod(math.factorial(i) for i in counts)/4**g
            total+=weight
            arms=np.repeat(np.arange(4),counts)
            r=table[:,:,arms,0]
            coeff=advantages(r,method)
            if method=='inverse8':
                # Separate diagnostic on binary rewards, with an inverse multiplier.
                coeff=advantages(r,'win8')
                p=(r>0).mean(-1,keepdims=True)
                coeff/=np.where((p>0)&(p<1),4*p*(1-p),1.)
            grad=coeff@(np.eye(4)[arms]-.25)/g
            mean+=weight*grad
            moment+=weight*(grad**2).sum(-1)
        assert abs(total-1)<1e-10
    by_map=mean.mean(axis=1)
    mu=by_map.mean(axis=0)
    # Total variance = conditional draw variance + map selection variance.
    action_noise=(moment-(mean**2).sum(-1)).mean()/(2*m)
    map_noise=((by_map-mu)**2).sum(-1).mean()*(n-m)/((n-1)*m)
    return mu,float(action_noise),float(map_noise)

def main():
    table=read_table(ROOT/'games.jsonl')['train']
    report={}
    for target,methods in [('win8',['win8','win4','fit4','inverse8']),
                           ('enum4',['grpo8','grpo4','grpo2','rloo4','enum4'])]:
        gold=moments(table,target)[0]
        report[target]={}
        for method in methods:
            mu,noise,maps=moments(table,method)
            bias2=float(((mu-gold)**2).sum())
            assert noise>=-1e-12
            if method=='rloo4':assert bias2<1e-20
            report[target][method]=dict(mean=mu.tolist(),bias2=bias2,action_variance=noise,
                                         map_variance=maps,mse=bias2+noise+maps)
            print(target,method,'bias2, sampling, map, MSE',np.round([bias2,noise,maps,bias2+noise+maps],9))
    (ROOT/'moments.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()

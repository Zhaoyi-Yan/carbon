"""Genesis 4: residual toroidal policy with pooled global context at each block."""
import torch
from torch import nn


class GlobalNet(nn.Module):
    def __init__(self, width=64, blocks=6):
        super().__init__()
        self.register_buffer('edge',torch.arange(-1,16)%15,persistent=False)
        self.start=nn.Sequential(nn.Conv2d(56,width,1,bias=False),nn.BatchNorm2d(width),nn.ReLU())
        self.layers=nn.ModuleList(nn.Sequential(nn.Conv2d(width,width,3,bias=False),
                              nn.BatchNorm2d(width)) for _ in range(blocks*2))
        self.context=nn.ModuleList(nn.Linear(width,width,bias=False) for _ in range(blocks))
        self.pi=nn.Conv2d(width,8,1)
        self.v=nn.Sequential(nn.Linear(width*2,48),nn.ReLU(),nn.Linear(48,3))

    def forward(self,x):
        x=self.start(x)
        for i,conv in enumerate(self.layers):
            if i%2==0:
                skip=x
            x=conv(x.index_select(2,self.edge).index_select(3,self.edge))
            if i%2:
                global_signal=self.context[i//2](x.mean((2,3)))
                x=x+skip+global_signal[:,:,None,None]
            x=torch.relu(x)
        features=torch.cat((x.mean((2,3)), x.amax((2,3))),dim=1)
        return self.pi(x),self.v(features)

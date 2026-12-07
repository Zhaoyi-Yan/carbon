import torch
from torch import nn


class Residual(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.first=nn.Conv2d(width,width,3,padding=1,padding_mode='circular')
        self.context=nn.Linear(width,width)
        self.second=nn.Conv2d(width,width,3,padding=1,padding_mode='circular')

    def forward(self,x):
        z=self.first(x).relu()
        z=z+self.context(z.mean((2,3)))[:,:,None,None]
        return (x+self.second(z)).relu()


class Policy(nn.Module):
    def __init__(self,planes,width=48):
        super().__init__()
        self.stem=nn.Conv2d(planes,width,3,padding=1,padding_mode='circular')
        self.style=nn.Embedding(5,width)
        self.blocks=nn.Sequential(*(Residual(width) for _ in range(3)))
        self.head=nn.Conv2d(width,13,1)
        self.offset=nn.Embedding(5,13)
        nn.init.normal_(self.style.weight,std=.08)
        nn.init.zeros_(self.offset.weight)

    def forward(self,x,style):
        h=(self.stem(x)+self.style(style)[:,:,None,None]).relu()
        return self.head(self.blocks(h)).flatten(2)+self.offset(style)[:,:,None]

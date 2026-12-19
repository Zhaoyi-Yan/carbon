"""DeepSets policy. Team context modulates each move, including both bases."""
import torch
from torch import nn
from core import N_FEATURES, N_GLOBAL


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(N_FEATURES,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU())
        self.team=nn.Sequential(nn.Linear(128+N_GLOBAL,512),nn.ReLU(),
             nn.Linear(512,512),nn.ReLU(),nn.Linear(512,512),nn.ReLU(),
             nn.Linear(512,512),nn.ReLU(),nn.Linear(512,64))
        self.head=nn.Linear(64,1,bias=False)
        with torch.no_grad():
            self.head.weight.mul_(.2)

    def forward(self,x,g):
        features=self.local(x)
        # Padded worker tokens cannot participate in either pool.
        live=(x[:,:10,0,:2].sum(-1)>0)
        mask=torch.cat([live,torch.ones_like(live[:,:2])],1)
        h=features*mask[:,:,None,None]
        pooled=torch.cat((h.sum((1,2))/(5.*mask.sum(1,keepdim=True)),h.amax((1,2)),g),1)
        context=self.team(pooled).tanh()
        return self.head(features).squeeze(-1)+(features*context[:,None,None,:]).sum(-1)*.35


class PPO(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=Actor()
        self.critic=nn.Sequential(nn.Linear(N_GLOBAL,384),nn.ReLU(),nn.Linear(384,384),
                                  nn.ReLU(),nn.Linear(384,1))

    def scores(self,x,g):
        return 4.*torch.tanh(self.actor(x,g)/4.)

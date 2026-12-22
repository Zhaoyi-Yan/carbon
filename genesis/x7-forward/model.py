"""Small shared side encoder, opponent interactions, regression heads and a symmetric win logit."""
import numpy as np
import torch
from torch import nn


class TeamValue(nn.Module):
    def __init__(self, n, heads):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n,128), nn.LayerNorm(128), nn.SiLU(),
                                     nn.Linear(128,96), nn.SiLU(), nn.Dropout(.12))
        self.core = nn.Sequential(nn.Linear(192,128), nn.LayerNorm(128), nn.SiLU(),
                                  nn.Dropout(.18), nn.Linear(128,96), nn.SiLU())
        self.reg = nn.Linear(96,heads-1)
        self.winner = nn.Linear(96,1)

    def forward(self, x):
        z = self.encoder(x)
        z = self.core(torch.cat([z,z.flip(1)],dim=2))
        w = self.winner(z)
        return torch.cat([self.reg(z), w-w.flip(1)],dim=2)


def decode(p,mu,sd):
    y = p.copy()
    y[:,:,:-1] = y[:,:,:-1]*sd+mu
    y[:,:,-1] = 1/(1+np.exp(-np.clip(y[:,:,-1],-30,30)))
    return y


def load_model(file,device):
    with np.load(file) as f:
        xmu,xsd,ymu,ysd = [f[k] for k in ('xmu','xsd','ymu','ysd')]
        model = TeamValue(len(xmu),len(ymu)+1)
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
    model.to(device).eval()

    @torch.no_grad()
    def predict(x):
        inputs = torch.from_numpy(np.clip((x-xmu)/xsd,-6.,6.).astype(np.float32)).to(device)
        p = torch.cat([model(b) for b in inputs.split(512)]).cpu().numpy()
        return decode(p,ymu,ysd)
    return model,predict

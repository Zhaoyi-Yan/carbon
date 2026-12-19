"""Genesis. Own observation history only. No upstream policy or pretrained weights."""
import base64
import io
import math
import zlib
import numpy as np
import torch
from torch import nn

MOVES = ('', 'UP', 'RIGHT', 'DOWN', 'LEFT')
HIRES = ('', 'RECCOLLECTOR', 'RECPLANTER')
GRID = np.arange(225).reshape(15, 15)
Y, X = np.divmod(GRID.ravel(), 15)
DST = np.stack([GRID.ravel(), (Y-1)%15*15+X, Y*15+(X+1)%15,
                (Y+1)%15*15+X, Y*15+(X-1)%15], 1)
DX = abs(X[:, None]-X)
DY = abs(Y[:, None]-Y)
DIST = np.minimum(DX, 15-DX)+np.minimum(DY, 15-DY)
MIRROR = np.array([GRID, GRID[::-1], GRID[:, ::-1], GRID[::-1, ::-1]]).reshape(4, -1)
CHANNELS = 38


def home_dist(team):
    return DIST[list(team[1].values())].min(0)


class History:
    def __init__(self):
        self.c = np.full(225, 9.4, np.float32)
        self.certainty = np.zeros(225, np.float32)
        self.workers = {}
        self.last = {}
        self.trees = set()
        self.distances = None

    def update(self, view, cfg):
        t, side, pl = view['step'], view['player'], view['players']
        if self.distances is None:
            self.distances = [home_dist(p) for p in pl]
        visible, stopped, trees = [], set(), set()
        self.last = self.workers
        self.workers = {}
        for i, p in enumerate(pl):
            trees.update(q for q, _ in p[3].values())
            for uid, (q, cargo, kind) in p[2].items():
                collector = kind == 'COLLECTOR'
                self.workers[uid] = q, cargo
                if i == side:
                    visible.extend([q] if collector else DST[q, 1:])
                if uid in self.last and self.last[uid][0] == q:
                    stopped.add(q)
                    if i != side and collector and cargo > self.last[uid][1]:
                        # Public change of carried carbon is a noisy mining signal.
                        self.c[q] = min(100, (cargo-self.last[uid][1])*(1/cfg['initialCollectRate']-1))
                        self.certainty[q] = .7
        if t:
            factor = np.full(225, 1+cfg['regenRate'], np.float32)
            if trees:
                around = DST[list(trees), 1:].ravel()
                factor[around] = 1
                mature = list(trees & self.trees)
                if mature:
                    np.add.at(factor, DST[mature, 1:].ravel(), -cfg['cellAbsorptionRate'])
            factor[list(stopped)] = 1
            np.minimum(self.c*factor, cfg['maxCellCarbon'], out=self.c)
            self.certainty *= .992
            expired = list(self.trees-trees)
            self.c[expired] = cfg['co2FrmWithered']
            self.certainty[expired] = 1
        self.trees = trees
        blocked = list(trees) + [b for p in pl for b in p[1].values()]
        self.c[blocked] = 0
        self.certainty[blocked] = 1
        self.visible = np.zeros(225, np.float32)
        if visible:
            self.visible[visible] = 1
            values = np.asarray(view['carbon'], np.float32)[visible]
            for reflection in MIRROR[1:]:
                q = reflection[visible]
                weak = self.certainty[q] == 0
                self.c[q[weak]] = values[weak]
                self.certainty[q[weak]] = .5
            self.c[visible] = values
            self.certainty[visible] = 1

    def encode(self, view, side, cfg):
        pl, t = view['players'], view['step']
        left = cfg['episodeSteps']-1-t
        f = np.zeros((CHANNELS, 225), np.float32)
        f[0] = self.c/100
        f[1] = self.certainty
        f[2] = self.visible
        f[3] = self.c[DST[:, 1:]].sum(1)/400
        alive = sum(age < cfg['treeLifespan'] for p in pl for q, age in p[3].values())
        price = cfg['plantCost'] + cfg['plantCostInflationRatio']*cfg['plantCostInflationBase']**alive
        for i, (cash, bases, workers, trees) in enumerate(pl):
            a = f[4+14*(side^i):18+14*(side^i)]
            dist = self.distances[i]
            a[0, list(bases.values())] = 1
            a[1] = dist/10
            for uid, (q, cargo, kind) in workers.items():
                collector = kind == 'COLLECTOR'
                a[2 if collector else 3, q] = 1
                a[4, q] = min(cargo/100, 4)
                if uid in self.last:
                    a[5, self.last[uid][0]] = 1
                if collector:
                    a[6, DST[q]] = np.maximum(a[6, DST[q]], 1/(1+cargo/20))
                    a[7, q] = min(1., (dist[q]+1)/max(1, left))
            for q, age in trees.values():
                a[8, q] = 1
                a[9, q] = age/50
            a[10] = min(cash/100, 2)
            a[11] = min(len(workers)/cfg['workerLimit'], 1)
            a[12] = len(trees)/10
            a[13] = min(1, cash/max(1, price if trees else cfg['plantCost']))
        f[32] = np.tanh((pl[side][0]-pl[side^1][0])/750)
        f[33] = min(price/200, 2)
        f[34:] = np.array([t/300, min(left/60, 1), min(left/15, 1), min(t/30, 1)])[:, None]
        return f.reshape(CHANNELS, 15, 15)


class Net(nn.Module):
    """Convolutions on the torus. Shared trunk with worker, hire and value outputs."""
    def __init__(self, width=48, blocks=4):
        super().__init__()
        self.register_buffer('edge', torch.arange(-1, 16)%15, persistent=False)
        self.start = nn.Sequential(nn.Conv2d(CHANNELS, width, 1, bias=False),
                                   nn.BatchNorm2d(width), nn.ReLU())
        self.convs = nn.ModuleList(nn.Sequential(nn.Conv2d(width, width, 3, bias=False),
                                    nn.BatchNorm2d(width)) for _ in range(2*blocks))
        self.pi = nn.Conv2d(width, 8, 1)
        self.v = nn.Sequential(nn.Conv2d(width, 16, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                               nn.Flatten(), nn.Linear(16, 3))

    def forward(self, x):
        x = self.start(x)
        for i, conv in enumerate(self.convs):
            if i%2 == 0:
                skip = x
            x = conv(x.index_select(2, self.edge).index_select(3, self.edge))
            x = torch.relu(x if i%2 == 0 else x+skip)
        return self.pi(x), self.v(x)


def load_net(raw):
    net = Net()
    with np.load(io.BytesIO(raw), allow_pickle=False) as w:
        net.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
    return net.eval()

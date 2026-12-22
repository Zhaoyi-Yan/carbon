"""Outcome features for the last 22 moves. No archived orders or future observations."""
import numpy as np


def _x9_features(st):
    # One row per side. In the final column of the board a second collector
    # can also deposit. No fixed one-worker-per-base delivery capacity.
    dmat = _X8_D
    h = 299 - st.step
    cs, ps, forest = [[], []], [[], []], [[], []]
    demand = [0] * 225
    for w in st.workers:
        if w.is_collector:
            cs[w.owner].append((w.pos, w.cargo))
        else:
            ps[w.owner].append(w.pos)
    for tr in st.trees:
        if tr.age < 50:
            forest[tr.owner].append(tr)
            for q in _X8_DIR[tr.pos]:
                demand[q] += 1
    soil = st.carbon
    rows = []
    for i in (0, 1):
        a, b = (dmat[q] for _, q in st.bases[i])
        foe = 1-i
        units = cs[foe]
        homes = [q for _, q in st.bases[i]]
        exits = [sum(dmat[q][z] <= 1 and v <= 10 for z, v in units) for q in homes]
        carried = [0., 0.]
        cargo = [0.] * 22
        for q, c in cs[i]:
            d = min(a[q], b[q])
            side = int(b[q] < a[q])
            slack = h-d
            cargo[0] += c
            cargo[1] += d
            cargo[2] += slack >= 1
            cargo[3] += max(0, slack)
            cargo[4] += soil[q]*(slack >= 1)
            cargo[5] += sum(soil[y] for y in _X8_DIR[q] if min(a[y], b[y])+2 <= h)
            if c <= 0 or slack < 0:
                continue
            carried[side] += c
            cargo[6] += c
            cargo[7] += c*(slack == 0)
            cargo[8] += c*(slack <= 2)
            cargo[9] += c*(d <= 1)
            cargo[10] += c*d
            cargo[11] += c*exits[side]
            cargo[12] += c*(abs(a[q]-b[q]) <= slack)
            threats = [(z, dmat[z]) for z, v in units if v <= c and dmat[q][z] <= d+2]
            cargo[13] += c*any(ds[q] <= 2 for z, ds in threats)
            cargo[14] += c*any(ds[q]+min(a[z], b[z]) == d for z, ds in threats)
            fast = safe = 0
            for y in _X8_DIR[q]:
                dist = min(a[y], b[y])
                if dist >= h or (dist and any(ds[y] <= 1 for z, ds in threats)):
                    continue
                fast += dist < d
                safe += 1
            cargo[15] += c*(safe == 0)
            cargo[16] += c*(fast == 0)
            cargo[17] += c*(fast > 1)
            cargo[18] += c*(fast == 0 and slack <= 1)
            cargo[19] += c*any(dmat[q][z] <= 1 for z, v in cs[i] if q != z)
            cargo[20] += c*sum(dmat[q][tr.pos] <= 2 for tr in forest[foe])
            cargo[21] += c*any(ds[q] <= 1 and min(a[z], b[z]) < d for z, ds in threats)
        trees = [0.] * 11
        for tr in forest[i]:
            d = dmat[tr.pos]
            life = min(h, 50-tr.age)
            nearest = min((d[z] for z in ps[foe]), default=16)
            own = min((d[z] for z in ps[i]), default=16)
            pot = 0.
            for y in _X8_DIR[tr.pos]:
                k = demand[y]
                pot += soil[y]*(1.-(1.-.0375*k)**life)/k
            trees[0] += life
            trees[1] += tr.last_abs
            trees[2] += tr.last_abs*life
            trees[3] += pot
            trees[4] += pot*(nearest < life)
            trees[5] += pot*(nearest < own and nearest < life)
            trees[6] += pot*(nearest < 2)
            trees[7] += pot*(nearest == 0)
            trees[8] += sum(d[z] < 2 for z, _ in units)
            trees[9] += max(0, life-nearest-1)
            trees[10] += pot*(life < h)
        rows.append([h, h*h, len(cs[i]), len(ps[i]), len(forest[i]), min(st.cash[i], 60),
                     min(exits), max(exits), min(carried), max(carried)] + cargo + trees)
    return rows

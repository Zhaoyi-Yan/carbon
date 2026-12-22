"""Per-team features and targets. Features read seven public player frames and current published tree receipts."""
from source import *
from lanes import history_info

FIELDS = ([f'net{h}' for h in (5,10,14,20,30)] + [f'bank{h}' for h in (5,10,20)] +
          [f'tree{h}' for h in (5,10,20,30)] + [f'hire{h}' for h in (5,10)] +
          [f'dead{h}' for h in (5,10)] + [f'pressure{h}' for h in (5,10)] +
          ['old5','future6','win'])


def pressure(p,i):
    enemies = fleet(p[1-i])
    return sum(any(D[q][b]<=1 and z<=10 for q,z in enemies.values()) for b in p[i][1].values())


def inputs_for_value(hist, income, t):
    assert len(hist)==7
    p = hist[-1]
    total = sum(len(side[3]) for side in p)
    expected = predict2(hist)['final']
    features = []
    for i,s in enumerate(p):
        cash,bases,w,trees = s
        us,they = fleet(s),fleet(p[1-i])
        planters = [q for q,_,k in p[1-i][2].values() if k=='PLANTER']
        home = list(bases.values())
        def dist(q):
            return min(D[q][b] for b in home)
        def closest(q,z):
            return min((D[q][x] for x,val in they.values() if val<=z),default=15)
        def guard(q):
            return min((D[q][x] for x in planters),default=15)
        def amount(u):
            return us[u][1]
        paid = [float(income[u]) for u in trees]
        vec = [t/299, np.log1p(max(0,cash)),min(cash,120),cash-p[1-i][0],
               len(us),len(w)-len(us),len(trees),total,sum(paid),sum(50-a for q,a in trees.values()),
               sum(a>=45 for q,a in trees.values()),sum(guard(q)<=2 for q,a in trees.values()),
               sum(income[u] for u,(q,a) in trees.items() if guard(q)<=2),
               sum(income[u]*min(14,50-a) for u,(q,a) in trees.items()),
               sum(z for q,z in us.values()),max([z for q,z in us.values()],default=0),
               sum(z==0 for q,z in us.values()),sum(z>=100 for q,z in us.values()),
               sum(closest(q,z)<=2 for q,z in us.values()),sum(z for q,z in us.values() if closest(q,z)<=2),
               sum(z for q,z in us.values() if z>0 and closest(q,z)>2 and dist(q)<=5)]
        for d in (1,2,3,5,8):
            vec += [sum(dist(q)<=d for q,z in us.values()),sum(z for q,z in us.values() if dist(q)<=d)]
        old = hist[-2][i][2]
        vec += [sum(z for u,(q,z) in us.items() if u in old and dist(old[u][0])>dist(q)),
                sum(z for u,(q,z) in us.items() if u in old and old[u][0]==q)]
        for h in (1,3,6):
            prev = hist[-h-1][i]
            vec += [cash-prev[0], len(set(prev[2])-set(w)),len(set(w)-set(prev[2])),
                    len(set(prev[3])-set(trees)),len(set(trees)-set(prev[3])),
                    sum(c for _,c in fleet(prev).values())]
        held,release = history_info(hist,i,home)
        vec += [sum(held.values()),len(release),pressure(p,i),sum(pressure(fr,i) for fr in hist)]
        for row in expected:
            vec.extend([sum(row[2*i:2*i+2]),max(row[2*i:2*i+2])])
        # Base features sorted by threat to avoid position / ID specific shortcuts.
        lanes = []
        for b in home:
            lanes.append([sum(z<=10 and D[q][b]<=1 for q,z in they.values()),
                          sum(z<=10 and D[q][b]<=3 for q,z in they.values()),
                          sum(z==0 and D[q][b]<=2 for q,z in us.values()),
                          sum(z for q,z in us.values() if D[q][b]<=4)])
        for lane in sorted(lanes,reverse=True):
            vec.extend(lane)
        features.append(vec)
    return np.array(features,dtype=np.float32)


def winner(b,i):
    end = b.frames[-1]
    def dead(s):
        return not s[2] and not s[3] and s[0]<30
    if dead(end[i])!=dead(end[1-i]):
        return float(dead(end[1-i]))
    gap = end[i][0]-end[1-i][0]
    return float(gap>0)+.5*(gap==0)


def targets(b,t):
    old = b.old_receipts(t,[5])[5]
    future = b.old_receipts(t+6,[5])[5]
    y = []
    for i in (0,1):
        keys = set(b.frames[t][i][2])
        vec = ([b.diff(t,h,i,'net') for h in (5,10,14,20,30)] +
               [b.diff(t,h,i,'bank') for h in (5,10,20)] +
               [b.tree(t,h,i) for h in (5,10,20,30)] +
               [b.diff(t,h,i,'hire') for h in (5,10)] +
               [len(keys-set(b.frames[t+h][i][2])) for h in (5,10)] +
               [pressure(b.frames[t+h],i) for h in (5,10)] +
               [old[i],future[i],winner(b,i)])
        assert len(vec)==len(FIELDS)
        y.append(vec)
    return y


def extract(job):
    m,data = job
    b = open_game(job)
    results = []
    for t in range(6, len(b.frames)-30,4):
        hist = b.frames[t-6:t+1]
        income = {u:v[1] for u,v in b.paid[t].items()}
        x = inputs_for_value(hist,income,t)
        y = targets(b,t)
        prior = predict2(hist)['final'][1]
        simple = [(hist[-1][0][0]-hist[-1][1][0])-(hist[0][0][0]-hist[0][1][0]),
                  sum(prior[:2])-sum(prior[2:])]
        results.append((m['game'],m['seed'],t,x,y,simple))
    return results


def build(sparse,check,workspace):
    decision = read(OUT/'decision.json')
    assert decision['passed'] and all(decision['checks'])
    games = inputs((sparse,check))
    manifest = read(OUT/'split.json')
    assert all(g[0]['seed']==m['seed'] and g[0]['game']==m['game'] for g,m in zip(games,manifest))
    stats = []
    with ProcessPoolExecutor(4) as pool:
        for part in ('train','validation','test'):
            jobs = [g for m,g in zip(manifest,games) if m['part']==part]
            samples = [a for chunk in pool.map(extract,jobs,chunksize=3) for a in chunk]
            game,seed,t,x,y,ref = map(np.asarray,zip(*samples))
            assert np.isfinite(x).all() and np.isfinite(y).all()
            path = workspace/(part+'.npz')
            np.savez(path,game=game,seed=seed,t=t,x=x,y=y.astype(np.float32),ref=ref.astype(np.float32))
            stats.append(dict(part=part,games=len(set(game)),maps=len(set(seed)),positions=len(t),
                              features=x.shape[2],data=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()))
    write(OUT/'samples.json',stats)


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))

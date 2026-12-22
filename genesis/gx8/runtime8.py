import base64
import numpy as np
# X8 team economy. Only public units, bases, cash and reported tree receipts.
_X8_D = tuple(tuple(min(abs(i//15-j//15),15-abs(i//15-j//15))+
                    min(abs(i%15-j%15),15-abs(i%15-j%15)) for j in range(225)) for i in range(225))
_X8_DIR = tuple(tuple(j for j,d in enumerate(row) if d==1) for row in _X8_D)


def _x8_public(players,paid):
    rows = []
    for cash,bases,workers,trees in players:
        cs,ps = [],[]
        for q,c,kind in workers.values():
            if kind=='COLLECTOR':
                cs.append((q,c))
            else:
                ps.append(q)
        forest = [(q,age,paid[u][1] if u in paid else 0.) for u,(q,age) in trees.items()]
        rows.append((cash,list(bases.values()),cs,ps,forest))
    return rows


def _x8_sim(st):
    rows = [(st.cash[i],[p for _,p in st.bases[i]],[],[],[]) for i in range(2)]
    for u in st.workers:
        if u.is_collector:
            rows[u.owner][2].append((u.pos,u.cargo))
        else:
            rows[u.owner][3].append(u.pos)
    for tr in st.trees:
        rows[tr.owner][4].append((tr.pos,tr.age,tr.last_abs))
    return rows


def _x8_history(before,now):
    out = []
    for p,q in zip(before,now):
        retained = set(q[2]).intersection(p[2])
        unload = sum(p[2][k][1] for k in retained if q[2][k][0] in q[1].values())
        out.append([len(set(q[2])-set(p[2])),len(p[2])-len(retained),len(set(q[3])-set(p[3])),
                    len(set(p[3])-set(q[3])),unload,min(300,max(-150,q[0]-p[0]))])
    return out


def _x8_features(rows,t,history):
    # Two seat-equivariant vectors. A route is evaluated against lighter rivals and
    # adjacent blockers. Multiple exits, competition and both homes affect its value.
    D = _X8_D
    left = 299-t
    result = []
    for i in (0,1):
        cash,home,cs,ps,trees = rows[i]
        _,away,enemies,enemy_ps,forest = rows[1-i]
        a,b = home
        da,db = D[a],D[b]
        exits = [sum(z<=10 and D[base][q]==1 for q,z in enemies) for base in home]
        n = len(cs)+len(ps)
        feats = [min(t,100),min(left,100),min(left,30),min(cash,120),min(cash,30),
                 cash>=30,cash>=20,n,len(cs),len(ps),n==10,len(trees),not trees,
                 len(cs)==0 and cash<30, min(exits),max(exits)]
        feats.extend(history[i])
        value = [0.]*23
        for q,c in cs:
            d = D[q]
            dist = min(da[q],db[q])
            enemy_base = min(d[away[0]],d[away[1]])
            if c<=10:
                value[0]+=1
                value[1]+=enemy_base<=1
                value[2]+=enemy_base<=3
                value[3]+=dist<=2
                value[4]+=sum(min(200,z) for x,z in enemies if z>c and d[x]<=2)
            if c<=0:
                continue
            value[5]+=c
            value[6]+=1
            value[7]+=c>=60
            value[8]+=c>=120
            value[9]+=c*min(9,dist)
            value[10]+=c*(dist<=1)
            value[11]+=c*(dist<=3)
            value[12]+=c*(dist<=6)
            value[13]+=c*(dist<=left)
            threats = [x for x,z in enemies if z<=c and d[x]<=dist+2]
            near = min((d[x] for x in threats),default=15)
            value[14]+=c*(near<=1)
            value[15]+=c*(near<=2)
            value[16]+=c*exits[int(db[q]<da[q])]
            if dist:
                safe=fast=0
                for y in _X8_DIR[q]:
                    k = min(da[y],db[y])
                    if k and any(D[y][x]<=1 for x in threats):
                        continue
                    safe+=1
                    fast+=k<dist
                value[17]+=c*(safe==0)
                value[18]+=c*(fast>0)
                value[19]+=c*(fast>1)
            value[20]+=c*any(d[x]+min(da[x],db[x])==dist for x in threats)
            value[21]+=c*any(d[x]==1 and z>0 for x,z in cs)
            value[22]+=c*sum(d[x]<=2 for x,age,pay in forest)
        feats.extend(value)
        tree = [0.]*12
        for q,age,pay in trees:
            life = max(0,50-age)
            d = D[q]
            enemy = min((d[x] for x in enemy_ps),default=16)
            guard = min((d[x] for x in ps),default=16)
            tree[0]+=life
            tree[1]+=pay
            tree[2]+=pay*min(6,life)
            tree[3]+=pay*min(20,life)
            tree[4]+=life<=6
            tree[5]+=age<=2
            tree[6]+=pay*(enemy<=2)
            tree[7]+=enemy<=1
            tree[8]+=enemy<guard
            tree[9]+=min(life,enemy,10)*pay
            tree[10]+=sum(d[x]<=2 for x,z in enemies)
            tree[11]+=min(life,left,15)
        feats.extend(tree)
        feats.extend([sum(min((D[q][x] for x,_,_ in forest),default=12)<=2 for q in ps),
                      sum(min((D[q][x] for x,c in enemies),default=12)<=1 for q in ps),
                      sum(min(da[q],db[q]) for q in ps)])
        result.append(feats)
    return result


def _x8_load(encoded):
    import io
    with np.load(io.BytesIO(base64.b85decode(encoded)),allow_pickle=False) as data:
        return {k:data[k].astype(np.float32) for k in data.files}


def _x8_forward(x,w):
    z = np.clip((x-w['mean'])*w['inv'],-6.,6.)
    def hidden(x,i):
        v = x@w[i+'w']+w[i+'b']
        return v/(1.+np.exp(np.clip(-v,-30,30)))
    a = hidden(z,'a')
    h = hidden(np.concatenate((a,a[:,::-1,:]),axis=2),'b')
    y = hidden(h,'c')@w['dw']+w['db']
    return y*w['scale']


def _x8_rank(worlds,mat,pid,history):
    # All alternatives face each same opponent command. Compare margin deltas
    # inside a column, keeping terminal payoffs and the final six moves exact.
    left = 299-worlds[0].step
    if left<6 or len(mat)<2:
        return
    live = np.flatnonzero(np.abs(mat.reshape(-1))<8)
    if not len(live):
        return
    rows = [worlds[k] for k in live]
    features = np.asarray([_x8_features(_x8_sim(st),st.step,history) for st in rows],np.float32)
    net = _x8_forward(features,_X8_WEIGHTS)[:,:,:4]
    if left>=30:
        estimate = net@np.array([.06,.14,.42,.38],np.float32)
    elif left>=20:
        estimate = .20*net[:,:,1]+.80*net[:,:,2]
    elif left>=10:
        estimate = .15*net[:,:,0]+.85*net[:,:,1]
    else:
        estimate = net[:,:,0]
    values = np.zeros(mat.size)
    values[live] = (estimate[:,pid]-estimate[:,1-pid]+
                    np.asarray([s.cash[pid]-s.cash[1-pid] for s in rows]))
    valid = (abs(mat)<8)
    values = values.reshape(mat.shape)
    center = values.sum(axis=0)/np.maximum(1,valid.sum(axis=0))
    bonus = .145*np.tanh((values-center)/180.)
    mat += np.where(valid,bonus,0.)
    _X8_COUNTS[0]+=1
    _X8_COUNTS[1]+=len(live)

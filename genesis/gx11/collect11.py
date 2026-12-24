"""Matched offline forks. Actor, legal observation, paired intervention and subsequent
reference trajectory are independent of which learner will later use the returns.
"""
from plan11 import *
import rollout as ro
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp,copy,time
import torch
import torch.nn.functional as F

def trunk(net):
    keys=['lift.w']+[f'blk{k}.w{i}' for k in range(6) for i in (1,2)]
    layers=[(torch.tensor(net.f[n]).reshape(192,-1,3,3).contiguous(memory_format=torch.channels_last),
             torch.tensor(net.f[n.replace('.w','.b')]).flatten()) for n in keys]
    def cv(x,i):
        return F.conv2d(F.pad(x,(1,1,1,1),mode='circular').contiguous(memory_format=torch.channels_last),*layers[i])
    def fast(x):
        z=cv(torch.from_numpy(x)[None],0)
        for j in range(1,13,2):z=z+cv(cv(z.relu(),j).relu(),j+1)
        return z.numpy().reshape(192,225)
    return fast

def init():
    global v257,nn,foes
    ro.init()
    actor=benchmark.load_strategy('x10_frozen',X10)
    nn=ro.net
    new=actor._v6entry._S['net']
    assert actor._V6_SRC==ro.pub._V6_SRC and new.cfg==nn.cfg
    for k in nn.f:
        if not k.startswith(('dec.m2','pol.','rec.')):assert np.array_equal(new.f[k],nn.f[k])
    nn.f=new.f
    old=benchmark.load_strategy('old257',W/'v257-source.py',source=FILES['v257'].read_bytes())
    assert old._V6_SRC==ro.pub._V6_SRC
    v257=old._v6entry._S['net']
    v257.fast=trunk(v257)
    foes={}
    torch.set_num_threads(1)

def prep_g(w,actor,name):
    if name not in ('G4','G6'):return None
    if name not in foes:foes[name]=benchmark.load_strategy('offline_'+name,FILES[name])
    m=foes[name]
    bases=[int(q) for p in w.s.players_obs() for q in p[1].values()]
    return m.BeliefTracker(1-actor,bases),m.HistoryTracker()

def opponent(state,side,name,h,gt):
    obs=state.observation(side)
    if name in foes:
        m=foes[name]
        c,mask=gt[0].update(obs)
        x=m.encode_planes(obs,c,mask,gt[1],m.DEFAULT_CFG)
        mv,rc,_=m._G4.forward_batch(x[None])
        return m.decode_actions(obs,mv[0],rc[0],m.DEFAULT_CFG)
    assert name=='v257'
    x=h['x']; st=v257.encode(x,v257.fast(ro.nm.planes_of(x)))
    return v257.decode(st)

def alternate(w,i,partner,hs,gt,default):
    j=1-i
    if partner=='X10':return default
    r=opponent(w.s,j,partner,hs[j],gt)
    if partner=='v257':r=w.commands(j,hs[j],r)
    benchmark.validate_actions(r,w.s.players_obs()[j])
    return r

def update_history(w,i,partner,gt):
    if gt is not None:
        obs=w.s.observation(1-i)
        c,mask=gt[0].update(obs)
        foes[partner].encode_planes(obs,c,mask,gt[1],foes[partner].DEFAULT_CFG)

def branch(w,commands,i,mixed,name,gmem,short,long,keep):
    gt=copy.deepcopy(gmem)
    saved=None;values=[]
    for j in range(1,long+1):
        w.s.advance(commands)
        if j==keep:saved=(w.branch(),copy.deepcopy(gt))
        if w.s.done:
            terminal=w.leaf(None)
            values+=[terminal]*(2-len(values))
            break
        hs=w.read()
        if j==short or j==long:values.append(w.leaf(hs))
        if j==long:break
        commands=[None,None]
        commands[i]=w.commands(i,hs[i],nn.decode(hs[i]))
        if mixed:
            commands[1-i]=alternate(w,i,name,hs,gt,None)
        else:
            if j<keep:update_history(w,i,name,gt)
            commands[1-i]=w.commands(1-i,hs[1-i],nn.decode(hs[1-i]))
    if len(values)==1:values.append(values[0])
    return np.stack(values),saved,int(w.s.done),j

def pressure(w,i):
    """Only used in the training sampler, based on information known before acting."""
    ps=w.s.players_obs();cash,bases,workers,trees=ps[i];ec,_,others,_=ps[1-i]
    own=[a for a in workers.values() if a[2]=='COLLECTOR']
    rival=[a for a in others.values() if a[2]=='COLLECTOR']
    carry=sum(a[1] for a in own)
    def dist(a,b):
        y,x=divmod(a,15);v,u=divmod(b,15)
        return min(abs(x-u),15-abs(x-u))+min(abs(y-v),15-abs(y-v))
    return [int(cash<60 and carry>=120),int(len(own)+2<=len(rival)),
            int(carry>=250 and all(any(dist(p,q[0])<=2 for q in rival) for p in bases.values())),
            int(w.s.step>=249 and abs(cash-ec)<300)]

def generate(row,smoke=False):
    output=W/'pairs'/('%04d.npz'%row['index'])
    if output.exists() and not smoke:
        with np.load(output) as z:assert int(z['seed'])==row['seed']
        return
    name=row['partner'];i=(row['index']//4)%2
    seed=row['seed'];g=random.Random(898241+seed)
    w=ro.World(seed)
    assert layout(w.s.carbon)==row['layout']
    gt=prep_g(w,i,name)
    records=[];roots=0
    while not w.s.done:
        t=w.s.step
        hs=w.read()
        d,items,feat=ro.candidates(hs[i])
        selection=ro.pick([(d,items,feat)],g)
        if smoke:
            ref=nn.decode(nn.encode(hs[i]['x']))
            assert ref['moves']==d['moves'] and ref['recruit']==d['recruit']
        act=w.commands(i,hs[i],d)
        foe=w.commands(1-i,hs[1-i],nn.decode(hs[1-i]))
        if selection is None:
            update_history(w,i,name,gt)
            w.s.advance([act,foe][::1-2*i])
            continue
        _,_,j,isbase,k,a,b=selection
        if isbase:alt=dict(d,recruit={**d['recruit'],k:b})
        else:alt=nn.decode(hs[i],forced={k:b})
        candidate=w.commands(i,hs[i],alt)
        assert act!=candidate
        altfoe=alternate(w,i,name,hs,gt,foe)
        q=g.choice([l for l in range(len(items)) if j!=l])
        tok=np.stack([feat[j],feat[q]])
        lg=np.stack([np.pad(items[l][2],(0,2*items[l][0]),constant_values=-1000.) for l in (j,q)])
        short=min(299-t,g.choice((3,4,5) if t<50 or t>=270 else (5,6,7,8)))
        long=min(299-t,50 if (roots+row['index'])%4==0 or t>=249 else 20)
        keep=min(long,g.randint(12,18))
        keep_alt=g.randrange(2)
        hard=pressure(w,i)
        # Both choices face the very same opponent reply at the root.
        keep_world=None;out=[];lengths=[];dones=[]
        for mixed in range(1 if name=='X10' else 2):
            replies=[foe,altfoe][mixed]
            pair=[];done=[];lens=[]
            for c,own in enumerate([act,candidate]):
                save_at=keep if not mixed and c==keep_alt else -1
                v,saved,terminal,n=branch(w.branch(),[own,replies][::1-2*i],i,mixed,name,gt,short,long,save_at)
                if save_at>0:keep_world=saved
                pair.append(v);done.append(terminal);lens.append(n)
            out.append((pair[1]-pair[0])*(1-2*i))
            lengths.append(lens);dones.append(done)
        if name=='X10':
            out*=2;lengths*=2;dones*=2
        idx=[t,short,i,isbase,items[q][0],a,b,keep_alt,long,keep,int(altfoe!=foe)]
        records.append((tok,lg,idx,out,hard,lengths,dones))
        roots+=1
        if not keep_world or (smoke and roots>=3):break
        w,gt=keep_world
    if smoke:return len(records)
    assert records
    arrays={k:np.stack(parts) for k,parts in zip(('tok','lg','idx','out','hard','lengths','dones'),zip(*records))}
    assert all(np.isfinite(a).all() for a in arrays.values())
    with output.with_suffix('.part').open('wb') as f:np.savez(f,seed=seed,**arrays)
    output.with_suffix('.part').replace(output)

def main():
    pin();(W/'pairs').mkdir(exist_ok=True)
    data=[r for r in read(E/'plan.json')['maps'] if r['partner']]
    if '--check' in sys.argv:
        init()
        for r in data[:4]+data[6:7]:print(r['partner'],generate(r,True))
        return
    spec=dict(plan=sha(E/'plan.json'),collector=sha(Path(__file__)),roll=sha(GEN/'gx10/rollout.py'))
    save(E/'collect.json',spec)
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn'),initializer=init) as pool:
        list(pool.map(generate,data))
    print('All paired samples complete')
if __name__=='__main__':main()

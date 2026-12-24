"""Offline paired action rollouts. No archived actions used as targets.
The next visited state is picked independently of branch scores.
"""
from core import *
import copy, time, importlib, multiprocessing as mp, math
from concurrent.futures import ProcessPoolExecutor

def init():
    global pub,net,enc,State,nm,torch
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    pub=make_parent()
    net=pub._v6entry._S['net']
    enc=pub._v6entry.Encoder
    nm=importlib.import_module(pub._V6_ROOT+'.model.net_np')
    State=importlib.import_module(pub._V6_ROOT+'.game.sim').State
    # Only in the offline data collector: capture the inputs to the existing FF layer.
    body=ast.literal_eval(next(s for s in PARENT.read_text().splitlines() if s.startswith("_V6_SRC['v6.model.net_np'] = ")).split(' = ',1)[1])[1]
    mark="            h = _ln(z, f['dec.ln2.g'], f['dec.ln2.b'])"
    assert body.count(mark)==1
    import textwrap
    code=textwrap.dedent(body[body.index('    def decode(self,'):body.index('    def run(self,')].replace(mark,"            self.features.append(z)\n"+mark))
    ns={};exec(code,nm.__dict__,ns)
    net.instrument=ns['decode'].__get__(net)
    # CPU data workers use Conv2d on the exact FP32 expanded parameters.
    keys=['lift.w']+[f'blk{k}.w{i}' for k in range(6) for i in (1,2)]
    layers=[(torch.tensor(net.f[key]).reshape(192,-1,3,3).contiguous(memory_format=torch.channels_last),
             torch.tensor(net.f[key.replace('.w','.b')]).flatten()) for key in keys]
    def cv(x,n):
        return F.conv2d(F.pad(x,(1,1,1,1),mode='circular').contiguous(memory_format=torch.channels_last),*layers[n])
    def trunk(inp):
        x=cv(torch.from_numpy(inp)[None],0)
        for i in range(1,13,2):x=x+cv(cv(x.relu(),i).relu(),i+1)
        return x.numpy().reshape(192,225)
    net.fast=trunk

class World:
    def __init__(self,seed):
        self.s=State.new_game(np.random.RandomState(seed))
        self.e=[enc({},hist_len=net.H) for i in range(2)]
    def branch(self):
        w=object.__new__(World)
        w.s=self.s.copy()
        w.e=copy.deepcopy(self.e,{id(e.cfg):e.cfg for e in self.e})
        return w
    def read(self):
        x=[self.e[k].update(self.s.observation(k)) for k in (0,1)]
        return [net.encode(j,net.fast(nm.planes_of(j))) for j in x]
    def commands(self,i,h,d):
        return self.e[i].decode(d['moves'],d['recruit'],h['x'])
    def leaf(self,st):
        if self.s.done:
            delta=self.s.reward[0]-self.s.reward[1]
            return np.array([np.sign(delta),math.asinh(delta/100.),delta])
        v=[net.heads(h)['value'] for h in st]
        return np.array([v[0]['win']-v[1]['win'],(math.asinh(v[0]['diff']/100)-math.asinh(v[1]['diff']/100))/2,self.s.cash[0]-self.s.cash[1]])
    def play(self,a,n):
        for j in range(n):
            if j:
                a=[self.commands(i,h,net.decode(h)) for i,h in enumerate(hs)]
            self.s.advance(a)
            if self.s.done:return None,self.leaf(None)
            hs=self.read()
        return hs,self.leaf(hs)

def candidates(st):
    net.features=[]
    d=net.instrument(st)
    t=[(0,k,v) for k,v in d['logits'].items()]+[(1,k,v) for k,v in d['recruit_logits'].items()]
    assert len(t)==len(net.features)
    return d,t,net.features

def pick(choices,g):
    # Sample one uncertain decision across both teams, not an outcome-based choice.
    pool=[]
    for i,(_,items,_) in enumerate(choices):
        for j,(base,k,v) in enumerate(items):
            a,b=np.argsort(-v)[:2]
            gap=float(v[a]-v[b])
            if gap<=4.0:
                pool.append((math.exp(-gap/1.3),i,j,base,k,int(a),int(b)))
    if not pool:return None
    return g.choices(pool,[r[0] for r in pool])[0]

def run(row,check=False):
    dst=R/'samples'/('%04d.npz'%row['index'])
    if dst.exists() and not check:
        with np.load(dst) as f:assert int(f['seed'])==row['seed']
        return
    seed=row['seed']; g=random.Random(106717+seed)
    w=World(seed)
    assert layout(w.s.carbon)==row['layout']
    hs=w.read();log=[];stats=[0]*6
    while not w.s.done:
        t=w.s.step
        ds=[candidates(h) for h in hs]
        if check:
            for idx,st in enumerate(hs):
                norm=net.encode(st['x'])
                assert abs(norm['X']-st['X']).max()<.0001
                normal=net.decode(norm)
                assert normal['moves']==ds[idx][0]['moves'] and normal['recruit']==ds[idx][0]['recruit']
        defaults=[w.commands(i,h,ds[i][0]) for i,h in enumerate(hs)]
        # Measure sequential conditioning without playing these independent decisions.
        for i,st in enumerate(hs):
            v=net.decode(st,first_only=list(ds[i][0]['moves']))
            base=ds[i][0]['moves']
            chosen=v['moves']
            stats[0]+=len(base);stats[1]+=sum(chosen[j]!=base[j] for j in base)
            stats[2]+=1;stats[3]+=int(chosen!=base)
            for nr,moves in enumerate((base,chosen)):
                dest=[int(nm.NEXT[st['ship_pos'][u],m]) for u,m in moves.items()]
                stats[4+nr]+=len(dest)-len(set(dest))
        selected=pick(ds,g)
        if selected is None:
            hs,_=w.play(defaults,1)
            continue
        _,i,j,isbase,k,a,b=selected
        w2=w.branch()
        d,items,features=ds[i]
        if isbase:
            changed=dict(d,recruit={**d['recruit'],k:b})
        else:
            changed=net.decode(hs[i],forced={k:b})
        other=list(defaults);other[i]=w2.commands(i,hs[i],changed)
        assert other[i]!=defaults[i] and other[1-i]==defaults[1-i]
        n=min(g.choice((3,4,5) if t<50 or t>=270 else (5,6,7,8)),299-t)
        keep_alt=g.random()<.50
        # Store the pre-FF token and original logits on both the intervention and one KL anchor.
        q=g.choice([l for l in range(len(items)) if l!=j])
        tok=np.stack([features[j],features[q]])
        lg=np.stack([np.pad(items[l][2],(0,2*items[l][0]),constant_values=-1000.) for l in (j,q)])
        hs,va=w.play(defaults,n)
        hs2,vb=w2.play(other,n)
        log.append((tok,lg,[t,n,i,isbase,items[q][0],a,b,int(keep_alt),int(w.s.done and w2.s.done)],(vb-va)*(1-2*i)))
        if keep_alt:w,hs=w2,hs2
        if check and t>=30:break
    if check:return len(log)
    assert w.s.done and len(log)>0
    tok,lg,idx,adv=map(np.stack,zip(*log))
    assert np.isfinite(tok).all() and np.isfinite(adv).all()
    with dst.with_suffix('.part').open('wb') as f:
        np.savez(f,seed=seed,tok=tok,lg=lg,idx=idx,adv=adv,stats=stats,last=w.s.step,cash=w.s.cash)
    dst.with_suffix('.part').replace(dst)

def collect():
    rows=[m for m in read(E/'plan.json')['maps'] if m['split']!='arena']
    (R/'samples').mkdir(exist_ok=True)
    save(R/'sample-plan.json',dict(plan=sha(E/'plan.json'),collector=sha(Path(__file__)),core=sha(HERE/'core.py')))
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn'),initializer=init) as pool:
        list(pool.map(run,rows))
    print('Frozen self-play panel complete')

if __name__=='__main__':
    if '--check' in sys.argv:
        init();t=time.monotonic()
        print('paired smoke',run(read(E/'plan.json')['maps'][0],True),time.monotonic()-t)
    else:collect()

"""Post-hoc leave-one-out checks on the 38 pre-identified archived alternatives."""
from post11 import *


MODES=('native_only','no_steer','no_pressure','no_risk','no_protection','all_off')


def init(path,sha):
    global saved
    d.init(path,sha,True)
    saved={name:getattr(d.v,name) for name in ('_portfolio11','_bias11','_response11','_fragile11','_protect11')}


def native(board,side,menu,anchor,options,memo):
    orders=[anchor]
    weights=[0.]
    for cmd,p in options:
        if cmd not in orders:
            orders.append(cmd)
            weights.append(min(0.,p-options[0][1]))
        if len(orders)>=16:break
    return orders,weights,[d.v._match11(menu,cmd) for cmd in orders],set()


def ablate(job):
    mode,entry=job
    v=d.v
    for name,fn in saved.items():setattr(v,name,fn)
    off=mode=='all_off'
    if off or mode=='native_only':v._portfolio11=native
    if off or mode=='no_pressure':v._response11=lambda b,s,mv,cfg,predicted,backup:(backup,{})
    if off or mode=='no_steer':
        def bias(b,s,mv,missions,depth):
            if s!=entry[2]:saved['_bias11'](b,s,mv,missions,depth)
        v._bias11=bias
    if off or mode=='no_risk':v._fragile11=lambda b,s:0.
    if off or mode=='no_protection':v._protect11=lambda rank,cap,*args:rank[:cap]
    return [dict(mode=mode,**r) for r in d.task(entry)]


def generate_ablation(out):
    targets={key(r) for r in readlog(out/'probes.jsonl.gz') if 'choices' in r and clear(r) is not None}
    jobs=[]
    for src,g,s,roots in d.sources():
        group={t:c for t,c in roots.items() if (src,g['seed'],s,t) in targets}
        if group:jobs.append((src,g,s,group))
    assert sum(len(j[-1]) for j in jobs)==len(targets)==38
    sha=json.loads((out/'schedule.json').read_bytes())['candidate']['sha256']
    with ProcessPoolExecutor(6,initializer=init,initargs=(out/'Genesis-G11.py',sha)) as pool:
        rows=[r for batch in pool.map(ablate,[(m,j) for m in MODES for j in jobs]) for r in batch]
    packed(out/'ablations.jsonl.gz',rows)


def check(out):
    old={key(r):r for r in readlog(out/'g6-trace.jsonl.gz') if clear(r) is not None}
    new={key(r):r for r in readlog(out/'g11-trace.jsonl.gz') if key(r) in old}
    data=readlog(out/'ablations.jsonl.gz')
    assert len(data)==len(MODES)*len(old)
    result={}
    for mode in MODES:
        group={key(r):r for r in data if r['mode']==mode}
        assert group.keys()==new.keys()==old.keys()
        counts=Counter()
        for k,r in group.items():
            x,y=old[k],new[k]
            j=clear(x)
            assert r['root_win']==x['root_win'] and r['choices'][j]['cash']==x['choices'][j]['cash']
            if mode=='all_off':assert x['picked']==r['picked'],k
            counts['different_from_g11']+=y['picked']!=r['picked']
            counts['matched_best']+=j==r['chosen']
            counts['retained_hit']+=j==r['chosen']==y['chosen']
            counts['new_hit']+=j==r['chosen'] and j!=y['chosen']
            counts['not_in_archive']+=r['chosen']<0
        result[mode]=counts
    return result


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--verify' in sys.argv:
        assert check(folder)==json.loads((folder/'ablation-summary.json').read_bytes())
    else:
        generate_ablation(folder)
        summary=check(folder)
        write(folder/'ablation-summary.json',summary)
        print(json.dumps(summary))

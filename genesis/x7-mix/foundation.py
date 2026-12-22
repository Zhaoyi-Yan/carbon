"""Immutable dependencies and matched archived inputs."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'x7-pairs'
sys.path.insert(0,str(PREV))
from common import (read,write,sha,digest,records,save,load_pairs,check,view,Book,full_layout,
                    orders,inputs_for_value,FIELDS,K,POLICY,FROZEN,frozen,fleet,D,GEN,BASE,FORWARD,
                    Counter,defaultdict,np,ProcessPoolExecutor,json,io,csv,gzip)
from behavior import raw,logits_for
from simulate import observed
from forecast import ADJ
OUT=ROOT/'evidence'
OLD=PREV/'evidence'
ARCHIVE=GEN/'g14/evidence/forks.jsonl.gz'
PARENT=GEN/'g12/evidence/actions.jsonl.gz'
SNAP=GEN/'x7-lanes/evidence/games.json'
PRIORITY=['unified','core','free_pruning','G13','fixed_score']
sys.path.insert(0,str(ROOT))


def table(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    for r in rows:
        w.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    f=OUT/(name+'.csv')
    if f.exists() or '--verify' in sys.argv:
        assert f.read_text()==buf.getvalue(),name
    else:
        f.write_text(buf.getvalue())


def supplemental():
    mothers=list(records(PARENT))
    pool=list(records(ARCHIVE))
    for j,control in enumerate([r for r in pool if r['arm']=='G12'],1):
        root=control['root']
        seed,side,op=root['key']
        options={r['arm']:r['log'] for r in pool if r['root']==root}
        def distinct(tag):
            a,b=options[tag][0][0],options['G12'][0][0]
            return a[side]!=b[side] and a[1-side]==b[1-side]
        mode=next((tag for tag in PRIORITY if distinct(tag)),None)
        if mode is None:
            continue
        g,=[m for m in mothers if m['seed']==seed and m['players'][side]['name']=='G12' and
            m['players'][1-side]['name']==op]
        meta=dict(panel='g14',case=j,side=side,seed=seed,t=root['t'],mode=mode,style=root['group'],
                  layout=full_layout(Book(seed).s[0].observation.full_carbon),
                  players=[p['name'] for p in g['players']],versions=[p['sha256'] for p in g['players']])
        yield meta,g['actions_and_post_cash'][:root['t']],[options[k][:20] for k in ('G12',mode)],None


def cases():
    main=load_pairs()
    assert [m for m,*_ in main]==read(OLD/'roots.json')
    extra=list(supplemental())
    assert len(extra)==13
    for key in ('seed','layout'):
        assert not {m[key] for m,*_ in extra} & {m[key] for m,*_ in main}
    return main+extra


def select_public(directory,jobs):
    from source import layout
    roster=read(BASE/'split.json')+[m for m,*_ in jobs]
    used_seeds={x['seed'] for x in roster}
    used_layouts={x['layout'] for x in roster}
    public=[r for r in read(SNAP) if r['split']=='extra']
    accepted=[]
    for m in public:
        code=layout((m,directory))
        if code in used_layouts or m['seed'] in used_seeds:
            continue
        used_seeds.add(m['seed'])
        used_layouts.add(code)
        # One fixed position per map. Enough future observations for tracing t+6 cargo.
        token=int(digest('mixture-01|'+str(m['game']))[:12],16)
        t=30+token%(min(269,m['turns']-11)-29)
        accepted.append(dict(**m,layout=code,t=t,side=m['game']%2))
    return accepted

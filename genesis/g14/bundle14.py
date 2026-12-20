"""Freeze G12/G13 controls, derive single-change ablations and two G6-based policies."""
from common14 import *
from bundle12 import build as build12

def verify_files(paths):
    lock(paths[:2])
    assert [digest(p) for p in paths]==[G4,G6,V12,V13]

def edit(text,old,new):
    assert text.count(old)==1,old[:80]
    return text.replace(old,new)

def trim(src,arm):
    a=src.index('            if roles and depth>=6:')
    b=src.index('        threshold=13.',a)
    src=src[:a]+'            score.append(.54*mid+.34*final[j]+.12*first[i]+11*lp[i])\n'+src[b:]
    if arm=='fixed_score':return src
    a=src.index('    if roles:\n        # Compare each route')
    b=src.index('    missions=[roles.get',a)
    src=src[:a]+src[b:]
    a=src.index('        if roles and depth<=2:')
    b=src.index('        slots=[',a)
    return src[:a]+src[b:]

def build(base,dst,arm):
    assert arm in ('core','unified') and dst.resolve()!=base.resolve()
    with TemporaryDirectory() as d:
        f=Path(d)/'opening.py'
        build12(base,f,opening=True,transport=False)
        src=f.read_text().split('\n',1)[1]
    if arm=='unified':
        key='def _plans(board, side, mv, rc, other_action, cfg, width):'
        src=edit(src,key,(HERE14/'proposals.py').read_text()+'\n\n'+key.replace('width):','width, diversify=False):'))
        src=edit(src,'    return [(dict(key), score) for key, score in plans.items()]',
                 '''    options = [(dict(key),score) for key,score in plans.items()]
    if diversify:
        return _propose14(board,side,items,options,hazard,cfg)
    return options''')
        src=edit(src,'options=_plans(board,side,blend_mv,blend_rc,predicted,cfg,14)',
                 'options=_plans(board,side,blend_mv,blend_rc,predicted,cfg,14,True)')
        src=edit(src,'def _g4_weights(obs):',"_G4_TRACE['extra']=0\n\ndef _g4_weights(obs):")
    data=('# Genesis G14 '+arm+'. Frozen G6 weights, opening liquidity, one common ranking.\n'+src).encode()
    assert len(data)<10_000_000
    assert not any(k in src for k in ('_G12_NEXT','_route_set12','_apply13','_push12','_worth13'))
    compile(data,str(dst),'exec')
    dst.write_bytes(data)
    return dict(arm=arm,bytes=len(data),sha256=digest(dst),base=G6)

def variants(paths,tmp):
    verify_files(paths)
    result={'G12':paths[2],'G13':paths[3]}
    for arm in ('fixed_score','free_pruning','core','unified'):
        f=tmp/(arm+'.py')
        if arm in ('core','unified'):build(paths[1],f,arm)
        else:f.write_text(trim(paths[2].read_text(),arm))
        result[arm]=f
    return {a:result[a] for a in ARMS14}

if __name__=='__main__':
    folder=Path(sys.argv[2])
    winner=json.loads((folder/'forks.json').read_bytes())['pick']
    print(build(Path(sys.argv[1]),folder/'Genesis-G14.py',winner))

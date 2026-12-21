"""Force one single-hire option to survive on one observed step; never deploy this probe."""
from trace import *

def preserve(task):
    label,path,s=task
    assert digest(path)==HASH[label]
    code=path.read_text()
    def repl(a,b):
        nonlocal code
        assert code.count(a)==1
        code=code.replace(a,b)
    repl('    score=first[keep]', '''    score=first[keep]
    global _saved,_probe
    _saved=None
    if board.step==9:
        # The strongest single-hire option already passed initial pruning.
        _saved=next(i for i in keep if sum(bid in plans[i] for bid in board.bases[side])==1)
        _probe=dict(plan=plans[_saved],prior=float(lp[_saved]),start=float(first[_saved]),indices=[],primary=anchor,
                    replies=replies)''')
    repl('        slots=[j*m+k for j in indices for k in range(m)]','''        if _saved is not None:
            single=keep.index(_saved)
            _probe['indices'].append([depth,float(score[single]),single in indices])
            if single not in indices:indices[-1]=single
        slots=[j*m+k for j in indices for k in range(m)]''')
    repl('    if score[j]>threshold and j:', '''    if _saved is not None:
        z=keep.index(_saved)
        _probe.update(depth=depth,score=float(score[z]),threshold=threshold,unpenalized=float(score[z]-11*lp[_saved]),
                      finalists=[plans[i] for i in keep])
    if score[j]>threshold and j:''')
    repl("    voted=[]", """    if _saved is not None:_probe['traces']=[]
    voted=[]""")
    repl('        score=_g4_combine(values,weights)', """        if _saved is not None:
            for a in (0,_saved):
                for j in range(m):
                    idx=keep.index(a)*m+j
                    b=states[idx]
                    _probe['traces'].append(dict(depth=depth,reply=j,anchor=bool(a==0),value=float(values[idx]),
                        cash=list(map(float,b.cash)),trees=[len(x) for x in b.trees],
                        collectors=[sum(x[2]=='COLLECTOR' for x in team.values()) for team in b.workers],
                        next=actions[2*idx:2*idx+2]))
        score=_g4_combine(values,weights)""")
    mod=benchmark.load_strategy('survival',path,source=code.encode())
    mod._CLOCK=lambda:0.
    st,env=benchmark.new_game(PROBE,300)
    ob=fixed(mod,st,env,s)
    a=mod.agent(ob,env.configuration)
    observed=origin()['actions_and_post_cash'][9][0][1-s]
    assert observed in mod._probe['replies']
    return dict(name=label,seat=s,chosen=a,actual_reply_index=mod._probe['replies'].index(observed),**mod._probe)

if __name__=='__main__':
    out,g4,x2=map(Path,sys.argv[1:4])
    with ProcessPoolExecutor(4) as pool:
        records=list(pool.map(preserve,[(k,f,s) for k,f in [('G4',g4),('X2',x2)] for s in (0,1)]))
    if '--verify' in sys.argv:assert read(out/'survival.json')==records
    else:write(out/'survival.json',records)
    for r in records:
        print(r['name'],r['seat'],r['depth'],round(r['score'],2),round(r['unpenalized'],2),r['threshold'],r['plan']==r['chosen'])

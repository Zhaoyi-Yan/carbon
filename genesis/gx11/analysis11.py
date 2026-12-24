"""Descriptive checks after the complete experiment. No policy fitting or replay branches."""
from plan11 import *
import gzip,json,importlib
def main():
    assert (E/'test.json').is_file()
    pub=benchmark.load_strategy('parent_probe',X10)
    sim=importlib.import_module(pub._V6_ROOT+'.game.sim')
    summary={};cases=[]
    for stage in ['screen','confirm']:
        if not (E/(stage+'-results.json')).exists():continue
        f=E/(stage+'-actions.jsonl.gz')
        with gzip.open(f) as z:games=list(map(json.loads,z))
        summary[stage]=dict(sha256=sha(f),games=len(games),full=sum(r['turns']==299 for r in games),
              slow=sum(p['slow_steps'] for r in games for p in r['players']),faults=sum(bool(p['failure']) for r in games for p in r['players']))
        for j,g in enumerate(games):
            if g['turns']==299:continue
            names=[p['name'] for p in g['players']]
            k=next(i for i,v in enumerate(names) if v!='Tingchao' and (stage=='screen' or v!='X10'))
            s=sim.State.new_game(np.random.RandomState(g['seed']))
            mismatch=[]
            for t,(moves,cash) in enumerate(g['actions_and_post_cash']):
                if stage=='confirm':
                    prior=pub.agent(s.observation(k),s.cfg.raw)
                    assert pub._V6_GUARD.stats[-1][2]=='net'
                    if prior!=moves[k]:mismatch.append(t)
                s.advance(moves)
                assert s.cash==cash
            assert s.done
            cases.append(dict(stage=stage,index=j,names=names,seed=g['seed'],turns=s.step,stocks=[
                [cash,len(workers),len(trees)] for cash,bases,workers,trees in s.players_obs()],
                different_from_X10=mismatch if stage=='confirm' else None))
    def norm(name):
        d=read(E/(name+'.json'))
        with np.load(E/(name+'.npz')) as patch:
            import ast
            s=next(l for l in X10.read_text().splitlines() if l.startswith('_V6_W = '))
            w=pub._v6rt.decode_weights(ast.literal_eval(s.split(' = ',1)[1]))
            dv=np.concatenate([(patch[k].astype(float)-w[k].astype(float)).ravel() for k in sorted(patch.files)])
        assert np.isclose(np.linalg.norm(dv),np.linalg.norm(list(d['norms'].values())))
        return dv
    n=norm('N');r=norm('R')
    control=dict(normN=float(np.linalg.norm(n)),normR=float(np.linalg.norm(r)),cosine=float((n@r)/(np.linalg.norm(n)*np.linalg.norm(r))))
    evidence=read(E/'plan.json')
    assert all(len(set(m[k] for m in evidence['maps']))==len(evidence['maps']) for k in ['seed','layout'])
    for label in VERSIONS:
        entry=read(E/(label+'.json'))
        if label!='R':
            assert entry['device']=='mps' and entry['chosen']==min(entry['validation'],key=lambda v:v['loss'])['epoch']
    save(E/'post.json',dict(program=sha(Path(__file__)),summary=summary,early=cases,random=control))
    print(summary,control)
    for c in cases:print(c['stage'],c['index'],c['stocks'],c['different_from_X10'])
if __name__=='__main__':main()

"""Post-run failure analysis on fixed histories. Never used in model selection."""
from core import *
import importlib
from collections import Counter
def dist(i,j):
    a,b=divmod(i,15);c,d=divmod(j,15)
    return min(abs(a-c),15-abs(a-c))+min(abs(b-d),15-abs(b-d))
def main():
    pub=make_parent()
    sim=importlib.import_module(pub._V6_ROOT+'.game.sim')
    games=list(map(json.loads,gzip.open(E/'games.jsonl.gz')))
    assert len(games)==40
    indices={3:0,35:0}
    out=[]
    for i,side in indices.items():
        g=games[i]
        assert g['players'][side]['name']=='X10'
        s=sim.State.new_game(np.random.RandomState(g['seed']))
        diff=[];after=[];log=[]
        for t,(cmd,cash) in enumerate(g['actions_and_post_cash']):
            p=pub.agent(s.observation(side),{})
            assert pub._V6_GUARD.stats[-1][2]=='net'
            if p!=cmd[side]:diff.append(t)
            s.advance(cmd);assert cash==s.cash
            a,b=s.players_obs()[side],s.players_obs()[1-side]
            def count(pl):return sum(v[2]=='COLLECTOR' for v in pl[2].values())
            bases=list(a[1].values())
            enemy=[v[0] for v in b[2].values() if v[2]=='COLLECTOR']
            stock=dict(step=t+1,cash=a[0],collectors=count(a),planters=len(a[2])-count(a),trees=len(a[3]),carry=round(sum(v[1] for v in a[2].values()),3),
                enemy_collectors=count(b),enemy_trees=len(b[3]),enemy_planters=len(b[2])-count(b),enemy_cash=b[0],
                near=[min((dist(u,v) for v in enemy),default=99) for u in bases])
            if i==3 and 153<=t+1<=296:after.append(stock)
            if t+1 in (20,21,24,50,100,142,152,153,200,250,279,296,297,298,299):log.append(stock)
        rec=dict(index=i,seed=g['seed'],seat=side,foe=g['players'][1-side]['name'],parent_diff_turns=diff,snapshots=log)
        if after:
            rec['stranded']=dict(turns=len(after),min_carry=min(r['carry'] for r in after),max_carry=max(r['carry'] for r in after),
                both_near2=sum(max(r['near'])<=2 for r in after),both_near1=sum(max(r['near'])<=1 for r in after),
                exact_base=sum(min(r['near'])==0 for r in after),parent_changes=sum(153<=t<=295 for t in diff))
        out.append(rec)
    save(E/'failure-cases.json',dict(script=sha(Path(__file__)),games=sha(E/'games.jsonl.gz'),cases=out))
    for r in out:print(r['seed'],r['parent_diff_turns'][:20],r.get('stranded'),r['snapshots'][-4])
if __name__=='__main__':main()

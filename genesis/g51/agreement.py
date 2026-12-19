"""Diagnostic only: compare greedy proposals with recorded G4 openings vs V2."""
from collections import Counter
from pathlib import Path
import gzip
import json
import sys
import tempfile
from environment import benchmark, HERE
from core import view_from_observation, Memory, encode, select, np, DIST, STEP
from export import bundle
from protocol import G4, MPS_TRAIN, splits
from simulator import orders
from zerosum_env.envs.carbon import carbon


def measure(game,raw,final):
    side=int(game['players'][1]['sha256']==G4)
    assert game['players'][side]['sha256']==G4
    st,env=benchmark.new_game(game['seed'],300)
    mem=Memory(1)
    counts=Counter()
    matches={key:Counter() for key in ('rules','initial','trained','tactical')}
    for t,(acts,cash) in enumerate(game['actions_and_post_cash'][:50]):
        obs=benchmark.observe(st,side,t)
        b=view_from_observation(obs)
        q,k,c,home,bank,tree=b
        belief=mem.see(b,np.array([obs.carbon],dtype='f'),t)
        x,prior,g=encode(b,belief,t)
        scores=prior+final.actor(x,g)
        estimates={'rules':select(b,prior)[0][0],
                   'initial':select(b,prior+raw.actor(x,g))[0][0],
                   'trained':select(b,scores)[0][0]}
        final._tactics(b,scores,t)
        final._expand(b,belief,scores,t)
        if hasattr(final,'_protect'):
            final._protect(b,belief,scores,t)
        estimates['tactical']=select(b,scores)[0][0]
        labels=orders(obs.players,acts)[0,side]
        mem.remember(b)
        for s in (0,1):
            st[s].action=acts[s]
        carbon.compute_next_board(st,env)
        new=st[0].observation.players
        assert [p[0] for p in new]==cash
        owned={p for p,age in new[side][3].values()}
        targets=np.flatnonzero(tree[0]<0)
        for j,a in enumerate(labels):
            if j>=10:
                if not a:
                    continue
                groups=['active_hire']
            elif not k[0,0,j]:
                continue
            else:
                groups=['worker']
                if k[0,0,j]==1:
                    groups.append('collector')
                else:
                    groups.append('planter')
                    pos=q[0,0,j]
                    if not a and pos in owned and tree[0,pos]<=0:
                        groups.append('seize' if tree[0,pos]<0 else 'plant')
                    if a and len(targets) and DIST[pos,targets].min()>DIST[STEP[pos,a],targets].min():
                        groups.append('move_toward_tree')
            counts.update(groups)
            for name,chosen in estimates.items():
                if chosen[j]==a:
                    matches[name].update(groups)
    return dict(seed=game['seed'],g4_seat=side,counts=counts,matches=matches)


def run(folder):
    with tempfile.TemporaryDirectory() as tmp:
        def model(name):
            path=Path(tmp)/(name+'.py')
            bundle(folder/(name+'.npz'),path,protect=splits(folder)[0]==MPS_TRAIN)
            return benchmark.load_strategy(name+'_offline',path,source=path.read_bytes())
        raw,final=model('random'),model('policy')
        base=HERE.parent/'g4'/'evidence'
        rows=[measure(json.loads(b),raw,final) for d in (base,base/'confirm')
              for b in gzip.open(d/'actions.jsonl.gz')]
    assert len(rows)==40
    counts=sum((r['counts'] for r in rows),Counter())
    matches={key:sum((r['matches'][key] for r in rows),Counter()) for key in rows[0]['matches']}
    pct={key:{k:round(100*m[k]/n,2) for k,n in counts.items()} for key,m in matches.items()}
    print(counts,pct)
    data=json.dumps(dict(counts=counts,percent=pct,rows=rows),indent=2)+'\n'
    if '--verify' in sys.argv:
        assert (folder/'agreement.json').read_text()==data
    else:
        (folder/'agreement.json').write_text(data)


if __name__=='__main__':
    run(Path(sys.argv[1]))

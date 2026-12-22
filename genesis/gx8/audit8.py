"""Summarize both unfiltered outcomes and strict pairs. Never fill a forfeit's margin."""
from pathlib import Path
import json,gzip,sys,csv
from statistics import mean
from build8 import HERE,sha,build
from timing8 import tighten
from tempfile import TemporaryDirectory
sys.path.insert(1,str(HERE.parent.parent))
import benchmark
benchmark.configure_engine()
from zerosum_env.envs.carbon import carbon


def audit(folder):
    with (folder/'games.csv').open() as f:
        games=list(csv.DictReader(f))
    played=json.loads((folder/'results.json').read_bytes())
    timing=json.loads((folder/'timing.json').read_bytes())
    assert timing['log']==sha(folder/'holdout.jsonl.gz')
    assert len(games)==40 and len(set((x['seed'],x['seat']) for x in games))==40
    assert sum(int(x['slow']) for x in games)==7
    counts={}
    for foe in ('Tingchao','G4','G6','overall'):
        rows=[x for x in games if foe in (x['opponent'],'overall')]
        def result(g):
            return dict(n=len(g),wins=sum(r['result']=='W' for r in g),
                        losses=sum(r['result']=='L' for r in g),
                        seats=[sum(r['seat']==k and r['result']=='W' for r in g) for k in ('0','1')])
        strict=[r for r in rows if int(r['counted'])]
        assert all(r['status']=='completed' and int(r['turns'])==299 for r in strict)
        assert all(abs(sum(float(r[k]) for k in ('bank','net_tree','hire_saving'))-float(r['margin']))<.003 for r in strict)
        margins={k:round(mean(float(r[k]) for r in strict),3)
                 for k in ('margin100','margin250','margin','bank','net_tree','hire_saving')}
        if foe!='overall':
            summary=played['holdout'][foe]['summary']
            assert result(strict)['wins']==summary['paired']['wins']
            assert abs(margins['margin']-summary['paired']['mean'])<.011
        counts[foe]=dict(all=result(rows),strict=result(strict),means=margins)
    unusual=[]
    with gzip.open(folder/'holdout.jsonl.gz','rt') as file:
        for g in map(json.loads,file):
            i=next(j for j,p in enumerate(g['players']) if p['name']=='X8')
            assert g['players'][i]['sha256']==timing['original']
            if g['turns']==299:
                continue
            s,e=benchmark.new_game(g['seed'],300)
            for act,cash in g['actions_and_post_cash']:
                for k in (0,1):
                    s[k].action=act[k]
                carbon.compute_next_board(s,e)
                assert [p[0] for p in s[0].observation.players]==cash
            pl=s[0].observation.players
            if g['status']=='completed':
                lost=pl[1-g['winner']]
                assert not lost[2] and not lost[3] and lost[0]<30
            else:
                assert g['players'][i]['failure']['kind']=='timeout'
            unusual.append(dict(seed=g['seed'],seat=i,foe=g['players'][1-i]['name'],state=g['status'],
                                turns=g['turns'],cash=[p[0] for p in pl],workers=[len(p[2]) for p in pl],
                                trees=[len(p[3]) for p in pl],winner=g['winner']))
    return dict(result=counts,nonstandard=unusual,stable=played['stable'],
                log=sha(folder/'holdout.jsonl.gz'),timing=sha(folder/'timing.json'))


if __name__=='__main__':
    folder=Path(sys.argv[1])
    summary=audit(folder)
    f=folder/'audit.json'
    if '--write' in sys.argv and not f.exists():
        f.write_text(json.dumps(summary,indent=2)+'\n')
    assert json.loads(f.read_bytes())==summary
    if '--parent' in sys.argv:
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'yan-QQ-X8.py'
            safe=Path(tmp)/'yan-QQ-X8-safe.py'
            info=build(Path(sys.argv[sys.argv.index('--parent')+1]),folder,dest)
            assert info==json.loads((folder/'delivery.json').read_bytes())
            tighten(dest,safe)
            assert sha(safe)==json.loads((folder/'timing.json').read_bytes())['variant']
    print('Outcome table and early finishes verified.')

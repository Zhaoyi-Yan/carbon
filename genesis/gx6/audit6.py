"""Compact the three offline probes and cross-check their derived facts."""
from pathlib import Path
import gzip
import json
import sys
from statistics import mean, median
from source6 import HERE, read, save, sha
from decisions6 import summarize as decisions
from holdings6 import totals
from orchard6 import summarize as orchard

DATA = HERE/'evidence'


def encode(x):
    return gzip.compress(json.dumps(x, separators=(',', ':'), sort_keys=True).encode(), mtime=0)


def check(folder, target, verify):
    data={}
    digests={}
    for name in ['decisions','orchard','holdings']:
        path=target/(name+'.json.gz')
        if not verify:
            source=read(folder/(name+'.json'))
            if path.exists():
                assert json.loads(gzip.decompress(path.read_bytes()))==source
            else:
                path.write_bytes(encode(source))
        data[name]=json.loads(gzip.decompress(path.read_bytes()))
        digests[name]=sha(path)
    trees=data['holdings']['details']
    rows=data['decisions']['rows']
    assert decisions(rows)==data['decisions']['summary']
    assert orchard(data['orchard']['games'])==data['orchard']['all_games']
    def key(x):
        return (x['seed'],x['seat'])
    base={key(g):g for g in read(DATA/'review.json')['games'] if g['opponent']=='Tingchao'}
    assert len(base)==20
    assert set(base)=={key(g) for g in data['orchard']['games']}
    assert len(rows)==100
    assert {(key(g),g['step']) for g in rows}=={(k,s) for k in base for s in [100,130,160,190,220]}
    for g in rows:
        assert g['shared_pool'][g['E']]==g['K']
        assert (g['E']!=g['X6'])==any(g['E_X6'].values())
        assert g['candidates']>=2
    comparisons={}
    for name in ('E','T','X6'):
        games=[g for g in trees if g['name']==name]
        sums=totals(games)
        assert sums==data['holdings']['summary'][name]
        seeds=sorted({g['seed'] for g in games})
        assert len(seeds)*2==len(games)
        if name=='X6':
            assert {key(g) for g in games}==set(base)
        def by_map(seed):
            def per_side(ours):
                subset=[t for g in games if g['seed']==seed for t in g['trees']
                        if (t['owner']==g['seat'])==ours]
                return dict(early=sum(t['held']<=10 for t in subset),planted=len(subset),
                            net=round(sum(t['net'] for t in subset),3))
            a,b=per_side(True),per_side(False)
            return dict(seed=seed,player=a,opponent=b,more_early=a['early']*b['planted']>b['early']*a['planted'])
        pairs=[by_map(s) for s in seeds]
        comparisons[name]=dict(maps=len(seeds),higher_early_loss=sum(g['more_early'] for g in pairs),
                               lower_net=sum(g['player']['net']<g['opponent']['net'] for g in pairs),pairs=pairs)
    middle=[g['sides'][0]['cash']-g['sides'][1]['cash'] for g in data['orchard']['games']]
    def gap(g,t):
        a,b=g['checkpoints'][str(t)]
        return a['cash']-b['cash']
    def omit(seed):
        return mean(gap(g,299) for g in base.values() if g['seed']!=seed)
    matches=dict(mean_middle=round(mean(middle),2),median_middle=round(median(middle),2),
                 gained_middle=sum(z>0 for z in middle),
                 same_leader_250_end=sum((gap(g,250)>0)==g['win'] for g in base.values()),
                 omit_map_1042605942=round(omit(1042605942),2),
                 omit_map_335412015=round(omit(335412015),2))
    touched={role:sum(g['E_X6'][role]>0 for g in rows) for role in ('collect','plant','base')}
    summary=dict(hashes=digests,decisions=decisions(rows),changed_by_role=touched,ledger=matches,
                 orchard=data['orchard']['all_games'],holdings=data['holdings']['summary'],by_map=comparisons)
    if verify:
        assert read(target/'audit.json')==summary
    else:
        save(target/'audit.json',summary)
    print('Verified 100 decisions, the 20 game accounts and 34 full map pairs.',matches,touched)


if __name__=='__main__':
    if sys.argv[1]=='--verify':
        check(None,DATA,True)
    else:
        check(Path(sys.argv[1]),DATA,False)

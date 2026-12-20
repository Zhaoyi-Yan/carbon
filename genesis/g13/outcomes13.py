"""Audit each side's delivery gaps, depot pressure and revenue after the closed batch."""
from common13 import *
from outcomes12 import replay,init,ci,count
from statistics import mean


def stats(rows,folder):
    report={}
    econ=json.loads((folder/'economy.json').read_bytes())['rows']
    for opp in ('G4','G6'):
        games=[g for g in rows if g['opponent']==opp]
        assert [(g['seed'],g['seat']) for g in games]==[(n,s) for n in SEEDS13 for s in (0,1)]
        group={}
        for i,label in enumerate(('G13',opp)):
            group[label]=count([z for g in games for z in g['trips'][g['seat']^i]])
            droughts=[(g['seed'],g['seat'],g['drought'][g['seat']^i]) for g in games]
            longest=max(droughts,key=lambda r:r[2]['duration'])
            group[label]['gaps']={str(t):sum(z['duration']>=t for _,_,z in droughts) for t in (20,30,50,100)}
            group[label]['gap_mean']=round(mean(z['duration'] for _,_,z in droughts),2)
            group[label]['worst']=list(longest)
        group['early']={k:ci([(g['seed'],g['early'][g['seat']][k]-g['early'][1-g['seat']][k])
                              for g in games]) for k in ('cash','work','first','bank')}
        group['full']={k:ci([(r['seed'],r['periods']['0-299'][k]) for r in econ if r['opponent']==opp])
                         for k in ('delta','bank','net','hiring')}
        report[opp]=group
    choices=json.loads((folder/'selection.json').read_bytes())
    report['paired']={}
    for stem in ('arms','guarded'):
        raw=json.loads((folder/(stem+'.json')).read_bytes())['rows']
        report['paired'][stem]={}
        for label,offset in [('attack',2),('defense',1),('joint',3)]:
            pairs=[(raw[i*4+offset],raw[i*4]) for i,z in enumerate(choices) if label=='joint' or label==z['group']]
            report['paired'][stem][label]={k:ci([(a['seed'],a[k]-b[k]) for a,b in pairs])
                    for k in ('margin24','net24','own','enemy')}
    return report


if __name__=='__main__':
    folder,base=map(Path,sys.argv[1:3])
    hero=json.loads((folder/'schedule.json').read_bytes())['candidate']['sha256']
    logs=readlog(folder/'actions.jsonl.gz')
    assert len(logs)==80
    with ProcessPoolExecutor(5,initializer=init,initargs=(base,)) as pool:
        rows=list(pool.map(replay,[(g,hero) for g in logs]))
    summary=stats(rows,folder)
    if '--verify' in sys.argv:
        assert readlog(folder/'journeys.jsonl.gz')==rows
        assert summary==json.loads((folder/'journeys.json').read_bytes())
    else:
        packed(folder/'journeys.jsonl.gz',rows)
        write(folder/'journeys.json',summary)
        print('Verified delivery windows on both seats of all 80 logs.')

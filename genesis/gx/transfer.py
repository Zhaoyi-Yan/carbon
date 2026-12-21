"""Report both complete common pairs and operational outcomes including timeouts."""
from report import *
from collections import Counter

def analyze_panel(folder):
    results=read(folder/'results.json')
    by={}
    counts={}
    for name in ('G4',*ARCH):
        rows={(o,r['seed'],r['seat']):r for o in RIVALS for r in results[name][o]['rows']}
        assert len(rows)==72
        by[name]=rows
        operational=Counter()
        timeouts=0
        for k,r in rows.items():
            p=r['players'][r['seat']]
            if r['status']=='completed':
                operational['win' if r['win'] else 'draw' if r['draw'] else 'loss']+=1
            else:
                assert r['status']=='forfeit' and p['failure']['kind']=='timeout'
                assert r['players'][1-r['seat']]['failure'] is None
                timeouts+=1
                operational['loss']+=1
        counts[name]=dict(scheduled=72,operational=operational,timeouts=timeouts,
                slow=sum(r['players'][r['seat']]['slow_steps'] for r in rows.values()),
                early=sum(r['status']=='completed' and r['turns']<299 for r in rows.values()),
                all_margin=round(mean(r['margin'] for r in rows.values()),3) if not timeouts else None)
    main=('G4','X1','X2')
    common=[k for k in by['G4'] if all(by[n][k]['counted'] for n in main)]
    synced={n:{k:by[n][k] for k in common} for n in main}
    stats={}
    for n,s in synced.items():
        rows=list(s.values())
        stats[n]=dict(n=len(rows),wins=sum(r['win'] for r in rows),draws=sum(r['draw'] for r in rows),
            mean=round(mean(r['margin'] for r in rows),3))
    paired={n+'-'+b:delta(synced[n],synced[b]) for n,b in [('X1','G4'),('X2','G4'),('X2','X1')]}
    return dict(all_external=counts,common_complete=stats,common_deltas=paired,
                excluded=[list(k) for k in by['G4'] if k not in common])


if __name__=='__main__':
    dest=Path(sys.argv[1])
    r=analyze_panel(dest)
    if '--verify' in sys.argv:assert r==read(dest/'transfer.json')
    else:locked(dest/'transfer.json',r)
    print(r['common_complete'])
    for k,v in r['common_deltas'].items():print(k,v['points'],v['margin'])

"""Small reproducible tables. Keep the complete local replay set separate."""
from study import *


def compare(rows,ranks,focus,rival=None,limit=None):
    group=[]
    for r in rows:
        if focus not in r['ids']:
            continue
        i=r['ids'].index(focus)
        other=r['ids'][1-i]
        if rival and rival!=other or limit and ranks.get(other,999)>limit:
            continue
        group.append((r,i))
    out=dict(games=len(group),wins=sum(r['periods']['0-299'][i]['cash']>r['periods']['0-299'][1-i]['cash'] for r,i in group))
    for key in ('0-100','0-299','225-299','250-299'):
        pairs=[(r['periods'][key][i],r['periods'][key][1-i]) for r,i in group]
        stat={}
        for field in ('cash','delta','cargo','stock','bank','net','hiring','lost','captured','trips','load','back_rate','hold_rate','plant','seize','collectors','trees'):
            diff=[a[field]-b[field] for a,b in pairs]
            stat[field]=dict(own=round(mean(a[field] for a,b in pairs),4),delta=round(mean(diff),4),
                             median=round(median(diff),4),positive=sum(z>0 for z in diff))
        out[key]=stat
    merges=[(r['match'],a) for r,i in group for a in r['shared'][i]]
    out['merges']={}
    for start in (0,225,290,297,298):
        data=[(mid,a) for mid,a in merges if a['step']>start]
        out['merges'][str(start)]=dict(events=len(data),matches=len(set(mid for mid,a in data)),
            arrivals=sum(len(a['arrivals']) for mid,a in data),
            carbon=round(sum(x['load'] for _,a in data for x in a['arrivals']),3),
            eliminated_cargo=round(sum(x['load'] for _,a in data for x in a['arrivals'] if x['dead']),3))
    return out


def summary(folder):
    rows=list(map(json.loads,gzip.open(folder/'study.jsonl.gz')))
    ranks=read(folder/'ranks.json')
    assert all(r['ids'][0]!=r['ids'][1] for r in rows)
    direct=next(r for r in rows if r['match']==DIRECT)
    assert direct['ids']==[DOU,ME]
    keep=('match','game','seed','sha256','snapshot','file','ids','names')
    ledger={k:direct[k] for k in keep}
    ledger.update(periods=direct['periods'],steps=[{k:r[k]for k in ('cash','cargo','stock','trees','near5')} for r in direct['series'][1]])
    ledger['other_steps']=[{k:r[k]for k in ('cash','cargo','stock','trees','near5')} for r in direct['series'][0]]
    ledger['events']=direct['events']
    save(folder/'direct.json',ledger)
    group={}
    for key,focus in [('G6',ME),('Dou25',DOU),('Dou26',NEW),('Tulzscha',TOP),('G4',PRE)]:
        group[key]=compare(rows,ranks,focus)
        if focus!=ME:
            group[key+'-top10']=compare(rows,ranks,focus,limit=10)
    group['Tulzscha-Dou25']=compare(rows,ranks,TOP,DOU)
    group['G6-matches']=[]
    for r in rows:
        if ME not in r['ids']:
            continue
        s=r['ids'].index(ME)
        def diff(k,f):
            z=r['periods'][k]
            return round(z[s][f]-z[1-s][f],2)
        group['G6-matches'].append(dict(match=r['match'],seat=s,rival=r['names'][1-s],t100=diff('0-100','cash'),
            t225=diff('190-225','cash'),stock225=diff('190-225','stock'),late_bank=diff('225-299','bank'),
            late_net=diff('225-299','net'),final=diff('0-299','cash')))
    save(folder/'groups.json',group)
    manifest=[{k:r[k] for k in keep}for r in rows]
    save(folder/'sources.json',manifest)
    save(folder/'same-base.json',[dict(match=r['match'],names=r['names'],groups=r['shared'])
                                 for r in rows if any(r['shared'])])
    print('games',len(rows),'max absolute full-game rounding residual',
          max(abs(x['other']) for r in rows for x in r['periods']['0-299']))
    print(group['G6-matches'])
    for k in ('G6','Dou25-top10','Dou26-top10','Tulzscha-top10','Tulzscha-Dou25'):
        g=group[k]
        print(k,g['games'],g['wins'],{f:round(g['225-299'][f]['delta'],2) for f in ('bank','net','lost','captured','load','trips')})
    print(group['Tulzscha-Dou25']['0-299']['captured'])


if __name__=='__main__':
    summary(Path(sys.argv[1]))

"""Endgame: isolate base throughput from pathing, combat, and future income."""
from study import *


def capacity(p,turns):
    # Exact maximum bipartite matching by subset DP on at most four base/turn slots.
    bases=list(p[1].values())
    slots=[(h,t) for h in bases for t in range(1,turns+1)]
    dp={0:0.}
    reachable=0.
    n=0
    for q,b,k in p[2].values():
        if k!='COLLECTOR' or b<=0:
            continue
        edges=[i for i,(h,t) in enumerate(slots) if D[q][h]<=t]
        if not edges:
            continue
        n+=1
        reachable+=b
        for occupied,score in list(dp.items()):
            for j in edges:
                bit=1<<j
                if not occupied&bit:
                    dp[occupied|bit]=max(dp.get(occupied|bit,0),score+b)
    return dict(n=n,reachable=round(reachable,3),single=round(max(dp.values()),3),gap=round(reachable-max(dp.values()),3))


def evaluate(out,pools):
    rows=[]
    for g in read(out/'sources.json'):
        path=pools[g['snapshot']]/g['file']
        assert digest(path)==g['sha256']
        steps=json.loads(gzip.decompress(path.read_bytes()))['steps']
        for j,team in enumerate(g['ids']):
            if team not in (ME,PRE,DOU,NEW,TOP):
                continue
            item=dict(team=team,match=g['match'],seat=j)
            for t in (297,298):
                item[str(t)]=capacity(steps[t][0]['observation']['players'][j],299-t)
            rows.append(item)
    summary={}
    for team in (ME,PRE,DOU,NEW,TOP):
        sample=[r for r in rows if r['team']==team]
        summary[team]=dict(games=len(sample))
        for t in ('297','298'):
            values=[r[t] for r in sample]
            summary[team][t]=dict(positive=sum(r['gap']>.001 for r in values),
                    gap=round(mean(r['gap'] for r in values),2),mean_reachable=round(mean(r['reachable'] for r in values),2))
        print(team[:6],summary[team])
    print([r for r in rows if r['match']==DIRECT])
    save(out/'pressure.json',dict(summary=summary,rows=rows))


if __name__=='__main__':
    out,*pools=map(Path,sys.argv[1:])
    evaluate(out,pools)

"""Follow marked loads in the previous experiment's same-start alternative branches."""
from report import emit
from panel import *

def study():
    cases=read(CROSS/'plan.json')['cases']
    out=[]
    for row in records(CROSS/'branches.jsonl.gz'):
        if row['arm'] not in ('lead','press'):
            continue
        c=cases[row['id']-1]
        i=c['seat']
        u=c['units'][0]
        t=c['t']
        b=c['base']
        src=next(x for n,x in enumerate(records(GEN/c['file'])) if n==c['index'])
        assert src['seed']==c['seed']
        seq=src['actions_and_post_cash'][:t]+[x[:2] for x in row['steps']]
        p,a,f,r=build(dict(split='cross',seed=c['seed'],game=dict(actions_and_post_cash=seq)))
        opposite=1-i
        c0=fleet(p[t][i])[u][1]
        if row['arm']=='press':
            kind=None
            for j in range(6):
                q,load=fleet(p[t+j][i])[u]
                dest=step(q,a[t+j][i].get(u))
                if u in p[t+j+1][i][2]:
                    continue
                who=[w for w,(x,z) in fleet(p[t+j][opposite]).items()
                     if step(x,a[t+j][opposite].get(w))==dest and z==load==0]
                if len(who)==1 and who[0] not in p[t+j+1][opposite][2]:
                    kind='exchange'
                break
            if not kind:
                continue
            arrival=sum(z for q,z in fleet(p[t+j][opposite]).values() if D[q][b]<=4)
            path=None
        else:
            j=0
            arrival=None
            what,k,w,_=f[t][u]
            if what!='carry' or k!=opposite:
                continue
            kind='take'
            path=trace(f,t,u,i,c0,WINDOWS)
        for h in WINDOWS:
            v=path[h] if path else None
            paid=sum(v['bank'][2*opposite:2*opposite+2]) if v else None
            out.append(dict(id=c['id'],seed=c['seed'],seat=i,foe=c['foe'],t=t,
                            event=kind,contact=j+1,h=h,defender_near=arrival,
                            captured=c0 if v else None,captor_paid=paid,
                            recovered=sum(v['bank'])-paid if v else None,
                            tree_loss=sum(v['tree']) if v else None,ground=v['ground'] if v else None,
                            still_carried=v['carried'] if v else None))
    return out

if __name__=='__main__':
    emit('marked_examples',study())

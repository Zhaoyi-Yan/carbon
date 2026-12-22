"""Offline diagnostic only. Does the forecast correctly order two already archived branches?"""
from crossing import predict2
from lanes import fleet,centers,D
from batch import GEN,records,read,OUT,build
from score import emit
from statistics import mean

SOURCE=GEN/'x7-cross/evidence'
def sign(x):
    return int(x>0)-int(x<0)

def inspect(case,row):
    g=next(g for j,g in enumerate(records(GEN/case['file'])) if j==case['index'])
    i,t=case['seat'],case['t']
    assert case['seed']==g['seed'] and case['foe']==g['players'][1-i]['name']
    seq=g['actions_and_post_cash'][:t]+[step[:2] for step in row['steps'][:11]]
    p,a,f,cash=build(dict(split='local',seed=case['seed'],game=dict(actions_and_post_cash=seq)))
    # Both versions see the same actual state one move into this arm.
    fore=predict2(p[t-5:t+2])
    def gap(b):
        return (sum(b[:2])-sum(b[2:4]))*(1-2*i)
    def change(h):
        return gap(cash[t+h])-gap(cash[t])
    press=any(D[b][q]<=1 and z<=10 for j,b in enumerate(centers(p[t+1]))
              for q,z in fleet(p[t+1][1-j//2]).values())
    def account_diff(j):
        return (cash[t+j][6+i]-cash[t+j][7-i])-(cash[t][6+i]-cash[t][7-i])
    return [dict(pressed=press,hire=account_diff(1+h),old=change(1)+gap(fore['old'][k]),final=change(1)+gap(fore['final'][k]),
                 bank=change(1+h),cash=(cash[t+1+h][4+i]-cash[t+1+h][5-i])-(cash[t][4+i]-cash[t][5-i]))
            for k,h in enumerate((3,5,10))]

def run():
    cases=read(SOURCE/'plan.json')['cases']
    arms={(r['id'],r['arm']):inspect(cases[r['id']-1],r) for r in records(SOURCE/'branches.jsonl.gz')}
    comparisons=[]
    for c in cases:
        alt=dict(reserve='reserve',restore='restore',press='press',convoy='pair')[c['test']]
        choices=[(alt,'original','primary')]
        if alt=='pair':
            choices+=[('lead','original','other'),('pair','lead','other')]
        for a,b,group in choices:
            for j,h in enumerate((3,5,10)):
                u,v=arms[c['id'],a][j],arms[c['id'],b][j]
                forecast={k:round(u[k]-v[k],5) for k in ('old','final','bank','cash','hire')}
                forecast['trees']=round(forecast['cash']-forecast['bank']+forecast['hire'],5)
                comparisons.append(dict(case=c['id'],seed=c['seed'],foe=c['foe'],t=c['t'],seat=c['seat'],
                    group=group,arm=a,control=b,pred_steps=h,elapsed=h+1,
                    pressed=u['pressed'] or v['pressed'],**forecast))
    return comparisons

if __name__=='__main__':
    comp=run()
    emit('branch_ranks',comp)
    for h in (3,5,10):
        primary=[x for x in comp if x['pred_steps']==h and x['group']=='primary']
        for name,rows in [('all',primary),('pressure',[x for x in primary if x['pressed']])]:
            print(h,name,len(rows),'changed',sum(x['old']!=x['final'] for x in rows))
            for y in ('bank','cash'):
                subset=[x for x in rows if x[y]!=0]
                print(y,len(subset),[(method,sum(x[method]*x[y]>0 for x in subset),sum(x[method]==0 for x in subset),
                      round(mean(abs(x[method]-x[y]) for x in rows),1)) for method in ('old','final')])

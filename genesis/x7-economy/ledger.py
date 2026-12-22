"""Reference labels and replay prefixes. The predictor sees a seven-frame slice only."""
from economy import GEN,H,predict,visible
from replay import (begin,advance,step,centers,transition,account,fleet,trace,
                    Counter,sha,read,records,write,Path,json,gzip)

class Book:
    def __init__(self,seed):
        self.s,self.e,self.v=begin(seed)
        self.frames=[]
        self.bal=[]
        self.flows=[]
        self.paid=[]
        self.maps=[]
        self.costs=[0.,0.]
        self.next_frame()

    def next_frame(self,game=None):
        if game is None:
            obs=self.s[0].observation
            maps=[z.observation.carbon for z in self.s]
            reported=obs.trees
            pl=obs.players
        else:
            obs=game[0]['observation']
            maps=[z['observation']['carbon'] for z in game]
            reported=obs['trees']
            pl=obs['players']
        self.frames.append(pl)
        self.paid.append(reported)
        self.maps.append(maps)
        if len(self.frames)==1:
            assert all(p[0]==80 for p in pl)
        row=[]
        for i,(money,bases,workers,trees) in enumerate(pl):
            row.append(dict(net=money,bank=self.v[i]['bank'],hire=self.v[i]['hire'],invest=self.costs[i]))
        self.bal.append(row)

    def append(self,orders,cash=None,frame=None):
        pre=self.frames[-1]
        if frame is None:
            now=advance(self.s,self.e,self.v,orders,cash)
        else:
            now=frame[0]['observation']['players']
            account(pre,now,orders,self.v)
        active=sum(age<50 for team in pre for q,age in team[3].values())
        for i in (0,1):
            fee=20 if not pre[i][3] else 20+5*1.235**active
            for u,(q,age) in now[i][3].items():
                if age==1:
                    self.costs[i]+=fee
                elif u in pre[1-i][3]:
                    self.costs[i]+=20.
        self.next_frame(frame)
        credit=[0.]*4
        self.flows.append(transition(pre,now,orders,centers(pre),credit))
        for k in (0,1):
            assert abs(sum(credit[k*2:k*2+2])-self.diff(len(self.frames)-2,1,k,'bank'))<.00001
            # Income also includes tie collisions paid to an extant tree.
            delta=self.tree(len(self.frames)-2,1,k)+self.diff(len(self.frames)-2,1,k,'invest')
            absorbed=sum(self.paid[-1][u][1] for u in now[k][3])
            assert delta+.0051>=absorbed,(len(self.frames),k,delta,absorbed)

    def diff(self,t,h,i,k):
        return self.bal[t+h][i][k]-self.bal[t][i][k]

    def tree(self,t,h,i):
        return self.diff(t,h,i,'net')-self.diff(t,h,i,'bank')+self.diff(t,h,i,'hire')

    def old_receipts(self,t,hs):
        # Follow every unit of starting cargo, including later transfers and recaptures.
        loads={h:[0.,0.] for h in hs}
        for i in (0,1):
            for u,(q,c) in fleet(self.frames[t][i]).items():
                if c>0:
                    for h,info in trace(self.flows,t,u,i,c,hs).items():
                        for k in (0,1):
                            loads[h][k]+=sum(info['bank'][2*k:2*k+2])
        return loads

    def estimate(self,t,side):
        p=self.frames[t-6:t+1]
        # Only side's masked map is materialized. No full_carbon access here.
        maps=[{x:m[side][x] for x in visible(a[side])} for a,m in zip(p,self.maps[t-6:t+1])]
        return predict(p,self.paid[t-6:t+1],maps,side,t)

    def labels(self,t,h,i,legacy):
        p=self.frames[t]
        ledger={key:self.diff(t,h,i,key) for key in self.bal[t][i]}
        ledger['tree']=self.tree(t,h,i)
        ledger['gross']=ledger['tree']+ledger['invest']
        ledger['fresh']=ledger['bank']-legacy
        assert ledger['fresh']>=-.0001
        ids=set(p[i][2])
        alive=[len(ids.intersection(s[i][2])) for s in self.frames[t+1:t+h+1]]
        ledger['days']=sum(alive)
        ledger['deaths']=len(ids)-alive[-1]
        ledger['lost']=sum(any(u in s[1-i][3] for s in self.frames[t+1:t+h+1]) for u in p[i][3])
        ledger['live']=len(self.frames[t+h][i][2])
        return ledger

    def naive(self,t,h,i):
        p=self.frames[t][i]
        return dict(bank=self.diff(t-5,5,i,'bank')*h/5,net=self.diff(t-5,5,i,'net')*h/5,
            tree=self.tree(t-5,5,i)*h/5,hire=self.diff(t-5,5,i,'hire')*h/5,
            gross=sum(self.paid[t][u][1]*min(h,50-age) for u,(q,age) in p[3].items()),
            live=len(p[2]),days=h*len(p[2]),deaths=0.,fresh=0.,lost=0.,invest=0.)

    def evaluate(self,t,side):
        predicted=self.estimate(t,side)
        hs=[h for h in H if t+h<len(self.frames)]
        old=self.old_receipts(t,hs)
        rows=[]
        for h,v in zip(hs,predicted):
            vals=[dict(estimate=v[i],truth=self.labels(t,h,i,old[h][i]),simple=self.naive(t,h,i))
                  for i in (side,1-side)]
            rows.append(dict(h=h,teams=vals))
        return rows

    @classmethod
    def public(cls,item,root):
        path=root/item['source']
        assert sha(path)==item['sha']
        doc=json.loads(gzip.decompress(path.read_bytes()))
        cfg=doc['configuration']
        assert cfg['randomSeed']==item['seed'] and cfg['plantCost']==cfg['seizeCost']==20
        assert cfg['plantCostInflationRatio']==5 and cfg['plantCostInflationBase']==1.235
        assert doc['statuses']==['DONE','DONE']
        book=cls(item['seed'])
        book.frames.clear();book.bal.clear();book.paid.clear();book.maps.clear()
        book.next_frame(doc['steps'][0])
        for pair in doc['steps'][1:]:
            book.append([p['action'] or {} for p in pair],frame=pair)
        return book

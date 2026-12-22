"""Attribute actual deposits and the first contact in each short return probe."""
from core import *


def detail(r):
    i=r['seat']
    s,e,v=begin(SEED)
    for o,m in lookup()[i]['actions_and_post_cash'][:55]:
        advance(s,e,v,o,m)
    target='player-%d-worker-%d'%(i,[8,7][i])
    moves=[]
    deposits=[]
    base=[64,70][i]
    bank0=v[i]['bank']
    for t,(o,m,_) in enumerate(r['steps'],55):
        pre=s[0].observation.players
        post=advance(s,e,v,o,m)
        for side in (i,1-i):
            for uid,(q,c,k) in pre[side][2].items():
                dest=step(q,o[side].get(uid))
                if dest in pre[i][1].values() and c>0:
                    deposits.append(dict(turn=t+1,worker=uid,base=dest,amount=round(c,4)))
        if t in (56,57,58):
            changes=[]
            for side in (i,1-i):
                for uid,(q,c,k) in pre[side][2].items():
                    dest=step(q,o[side].get(uid))
                    if min(dist(q,base),dist(dest,base))<=1:
                        after=post[side][2].get(uid)
                        changes.append(dict(id=uid,pos=q,move_to=dest,carbon=round(c,3),
                                        after=round(after[1],3) if after else None))
            moves.append(dict(step=t+1,changes=changes))
    assert abs(sum(a['amount'] for a in deposits)-(v[i]['bank']-bank0))<.001
    return dict(seat=i,depth=r['depth'],arm=r['arm'],first=target,contacts=moves,deposits=deposits)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    out=[detail(r) for r in records(folder/'route.jsonl.gz')]
    write(folder/'contacts.json',out)

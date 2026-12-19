"""Separate equal-capacity robustness check, no search on either side."""
import json
import sys
from pathlib import Path
from multiprocessing import Pool
import collect as c

def init96(path):
    path=Path(path)
    raw=path.read_bytes()
    assert c.hashlib.sha256(raw).hexdigest()==c.SHA
    c.players=[]
    for i in (0,1):
        p=c.load_strategy('root'+str(i),path,raw.rsplit(b'\n_net()\n',1)[0])
        p._SEARCH_OK=False
        assert p._POLICY.nb==6 and p._POLICY.p['emb'].shape[1]==96
        c.players.append(p)
def one(job):
    r=c.game(job)
    r.update(learner_channels=96,rival_channels=96)
    return r

if __name__=='__main__':
    jobs=[('equal96',i,seat,a) for i in range(24) for seat in (0,1) for a in range(4)]
    with open(sys.argv[2],'x') as out,Pool(7,initializer=init96,initargs=(sys.argv[1],)) as pool:
        for i,row in enumerate(pool.imap(one,jobs),1):
            out.write(json.dumps(row)+'\n')
            out.flush()
            if i%16==0:print(i,row['seconds'],flush=True)

"""Additional pre-specified panel after controller and primary trial were fixed.
The learner keeps the 32-channel model. Its opponent has the original
96-channel policy from v9 with search and the v9 search corrections off.
"""
from pathlib import Path
import json
from multiprocessing import Pool
import collect as c

def init96(path):
    c.init(path)
    full=c.load_strategy('v9root',Path(path),Path(path).read_bytes().rsplit(b'\n_net()\n',1)[0])
    full._SEARCH_OK=False
    assert full._POLICY.nb==6
    global pair
    pair=[c.players[0],full]

def match(job):
    c.players[:]=pair[::1 if job[2]==0 else -1]
    row=c.game(job)
    row['rival_channels']=96
    return row
if __name__=='__main__':
    import sys
    jobs=[('root96',i,seat,a) for i in range(16) for seat in (0,1) for a in range(4)]
    with open(sys.argv[2],'x') as out, Pool(7,initializer=init96,initargs=(sys.argv[1],)) as pool:
        for i,row in enumerate(pool.imap(match,jobs),1):
            out.write(json.dumps(row)+'\n')
            out.flush()
            if i%16==0:print(i,row['seconds'],flush=True)

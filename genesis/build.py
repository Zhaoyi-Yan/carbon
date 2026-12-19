"""Reproducible CPU single-file export. No native extension or data files at runtime."""
import base64
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE='9a73969d7a9abe8f7484a7c923c5decd510f5d5b3acffe30a1ac784ed64c96b5'
SEEDS=[1492608012,620132087,1869791734,902184433]

RUNNER='''
torch.set_num_threads(1)
NET=load_net(base64.b64decode(POLICY_B64))
with np.load(io.BytesIO(base64.b64decode(RANK_B64)),allow_pickle=False) as _data:
    RANK={k:_data[k] for k in _data.files}
del POLICY_B64, RANK_B64
_HISTORY=None


def agent(observation, configuration):
    global _HISTORY
    s=observation['player']
    if _HISTORY is None or observation['step']==0:
        _HISTORY=History()
    _HISTORY.update(observation,configuration)
    n,m,penalty=BUDGET
    plans,_,prior,f=proposals(NET,_HISTORY,observation,configuration,n,m)
    pick=choose(f,prior,RANK,penalty)
    return commands(observation['players'][s],plans[pick])
'''


def build(folder,path):
    config=json.loads((folder/'ranker.json').read_text())['chosen']
    budget=config['n'],config['m'],config['penalty']
    source='# Genesis G2, trained from initialization on the JUZI1/carbon-league-replays snapshot 14bc695f8f08.\n'
    source+='# Standard Carbon League map (15x15, two bases, ten workers per side).\n'
    source+=(HERE/'policy.py').read_text()
    search=(HERE/'search.py').read_text()
    source+='\n\n'+search[search.index('@torch.inference_mode()'):]
    for name,key in [('g1','POLICY_B64'),('ranker','RANK_B64')]:
        encoded=base64.b64encode((folder/f'{name}.npz').read_bytes()).decode('ascii')
        source+=f'\n{key} = (\n'+''.join(f'    "{encoded[i:i+112]}"\n' for i in range(0,len(encoded),112))+')\n'
    source+=f'BUDGET = {budget!r}\n'+RUNNER
    compile(source,str(path),'exec')
    raw=source.encode('utf-8')
    assert len(raw)<=10_000_000
    path.write_bytes(raw)
    return dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), budget=budget)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    result=build(folder,folder/'Genesis-G2.py')
    schedule=dict(seeds=SEEDS, candidate=result, baseline=BASE,
                  baseline_tag='carbon-baseline-yan-qq-orbit-v2',
                  revision='27901046df3c987846ecb6cc15c3af14a2b59dce')
    (folder/'schedule.json').write_text(json.dumps(schedule,indent=2)+'\n')
    print(result)

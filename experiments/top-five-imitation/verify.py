"""Exercise the exported entry point on withheld game observations and check parity."""
import argparse,gzip,hashlib,importlib.util,json,time
from pathlib import Path
import numpy as np
import torch
from network import Policy
from policy import NPLANES,fresh,encode,RECRUIT

here=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('cache',type=Path);a=p.parse_args()
spec=importlib.util.spec_from_file_location('standalone',here/'submission.py')
strategy=importlib.util.module_from_spec(spec)
spec.loader.exec_module(strategy)
src=json.loads((here/'sources.json').read_text())
sources={(r['id'],r['game']):r for r in src['games']}
rows=json.loads((here/'splits.json').read_text())
model=Policy(NPLANES);torch.set_num_threads(1)
model.load_state_dict({k:torch.from_numpy(v) for k,v in strategy._WEIGHTS.items()})
model.eval()
times=[];errs=[];games=[]
for st in range(5):
    for seat in (0,1):
        sample=next(r for r in rows if r['style']==st and r['fold']=='test' and r['seat']==seat)
        with gzip.open(a.cache/sources[sample['id'],sample['game']]['file']) as f:g=json.load(f)
        strategy._STYLE=st
        mem=fresh()
        for before in g['steps'][:-1]:
            shared=before[0]['observation']
            obs={k:shared[k] for k in ('step','players','trees')}
            obs.update(player=seat,carbon=before[seat]['observation']['carbon'])
            cfg=g['configuration'];own=obs['players'][seat];t=obs['step']
            started=time.perf_counter();acts=strategy.agent(obs,cfg);times.append(time.perf_counter()-started)
            assert isinstance(acts,dict)
            for k,move in acts.items():
                if k in own[1]:assert move in RECRUIT[1:]
                else:assert k in own[2] and move in strategy.ACTIONS[1:]
            if t==0:
                assert [RECRUIT.index(acts.get(k,'NONE')) for k in sorted(own[1])]==sample['opening']
            x=encode(obs,cfg,mem)
            if t in (0,60,170,295):
                with torch.inference_mode():
                    ref=model(torch.from_numpy(x[None]).float()*.01,torch.tensor([st]))[0].T.numpy()
                errs.append(float(abs(ref-strategy.logits(x,st,strategy._WEIGHTS)).max()))
        games.append({'id':sample['id'],'seat':seat,'style':st})
assert max(errs)<.001
f=here/'submission.py'
result={'games':games,'teacher_seat_frames':len(times),'p99_seconds':float(np.quantile(times,.99)),
        'max_seconds':max(times),'max_logit_error':max(errs),'bytes':f.stat().st_size,
        'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
(here/'runtime-check.json').write_text(json.dumps(result,indent=1)+'\n')
print({k:v for k,v in result.items() if k!='games'})

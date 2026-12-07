"""A/B final-20-turn joint home arrivals under identical historical enemy moves."""
import argparse,base64,collections,gzip,json,sys
from pathlib import Path
import numpy as np
from network import Policy
from policy import ACTIONS,NPLANES,propose,deploy
import torch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'vendor'))
from zerosum_env.envs.carbon.helpers import Board
from zerosum_env.envs.carbon import idgen

def report_group(fold,cache,model,episodes,sources,rules,enabled):
    metrics=[]
    for r in episodes:
        if r['fold']!=fold:continue
        src=sources[r['id'],r['game']]
        with gzip.open(cache/src['file']) as f:g=json.load(f)
        side=r['seat'];st=r['style'];cfg=g['configuration'];frames=g['steps']
        with np.load(cache/'frames'/(r['stem']+'.npz'),allow_pickle=False) as z:
            X=torch.from_numpy(z['X'][-20:]).float()*.01
        with torch.inference_mode():pred=model(X,torch.full((len(X),),st)).numpy().transpose(0,2,1)
        c=collections.Counter()
        for i,(before,after) in enumerate(zip(frames[-21:-1],frames[-20:])):
            obs0=before[0]['observation']
            obs={k:obs0[k] for k in ('step','players')}
            obs.update(player=side,carbon=before[side]['observation']['carbon'])
            s=pred[i];_,moves=propose(obs,cfg,s,st,rules[st],None)
            old=deploy(obs,cfg,s,moves,False)
            new=deploy(obs,cfg,s,moves,True)
            if old==new:continue
            own=obs['players'][side];pl=obs['players'];actual=after[side]['action'] or {}
            c['changed_turns']+=1
            for uid in own[2]:
                if old.get(uid)==new.get(uid):continue
                c['changed_orders']+=1
                c['raw_correct']+=int(old.get(uid)==actual.get(uid))
                c['joint_correct']+=int(new.get(uid)==actual.get(uid))
            full=dict(obs0,carbon=obs0['full_carbon'])
            ref=[frame['action'] or {} for frame in after]
            def assets(act):
                actions=ref.copy();actions[side]=act
                result=Board(full,cfg,actions).next().observation['players']
                diff=[]
                for j in (side,1-side):diff.append([result[j][0],sum(v[1] for v in result[j][2].values()),len(result[j][2])])
                return np.subtract(*diff)
            historical=assets(actual)
            expected=after[0]['observation']['players']
            def amounts(j):return np.array([expected[j][0],sum(w[1] for w in expected[j][2].values()),len(expected[j][2])])
            assert np.allclose(historical,amounts(side)-amounts(1-side),atol=.025)
            delta=assets(new)-assets(old)
            for k,v in zip(('cash_diff','cargo_diff','worker_diff'),delta):c[k]+=float(v)
            if enabled[st]:c['enabled_changed_turns']+=1
        metrics.append(dict(id=r['id'],seat=side,style=st,layout=r['layout'],**{k:round(v,3) for k,v in c.items()}))
    return metrics

def main():
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);args=p.parse_args()
    source=json.loads((here/'sources.json').read_text());sources={(r['id'],r['game']):r for r in source['games']}
    episodes=json.loads((here/'splits.json').read_text());evaluation=json.loads((here/'evaluation.json').read_text())
    torch.set_num_threads(1)
    model=Policy(NPLANES)
    with np.load(here/'weights.npz',allow_pickle=False) as w:model.load_state_dict({k:torch.from_numpy(w[k].astype(np.float32)) for k in w.files})
    model.eval()
    for side in (0,1):
        for k in ('worker','tree'):idgen._id_dict[f'player-{side}-{k}-']=1000000
    flags=evaluation['selected_on_validation']
    valid=report_group('valid',args.cache,model,episodes,sources,flags,[False]*5)
    def sums(rs,k):return sum(r.get(k,0) for r in rs)
    # Predeclared pooled gate, then a per-style veto when at least eight changed
    # orders show a loss of agreement. Training evidence suggested a shared rule.
    gains=[sums([r for r in valid if r['style']==st],'joint_correct')-sums([r for r in valid if r['style']==st],'raw_correct') for st in range(5)]
    admit=(sums(valid,'changed_orders')>=30 and sum(gains)>0 and sum(v>0 for v in gains)>=3 and sums(valid,'cash_diff')>0)
    enabled=[bool(admit and (gains[st]>=0 or sums([r for r in valid if r['style']==st],'changed_orders')<8)) for st in range(5)]
    test=report_group('test',args.cache,model,episodes,sources,flags,enabled)
    (here/'joint-evaluation.json').write_text(json.dumps({'enabled':enabled,'validation':valid,'test':test},indent=1)+'\n')
    blob=base64.b64encode((here/'weights.npz').read_bytes()).decode()
    src=(here/'policy.py').read_text()+f'\n_STYLE=0\n_RULES={flags!r}\n_ALLOW_JOINT={enabled!r}\n'
    src+=f"_blob=base64.b64decode({blob!r})\nwith np.load(io.BytesIO(_blob),allow_pickle=False) as _a:\n    _WEIGHTS={{k:_a[k].astype(np.float32) for k in _a.files}}\ndel _blob\n"
    compile(src,'submission.py','exec');(here/'submission.py').write_text(src)
    print('Joint permission',enabled,'validation gains',gains,'test changed and gains',sums(test,'changed_orders'),sums(test,'joint_correct')-sums(test,'raw_correct'))
if __name__=='__main__':main()

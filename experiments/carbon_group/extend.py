"""Extra control and generalization panel. Keep primary results separate."""
import json
import numpy as np
from evaluate import ROOT, N, T, METHODS, interval, read_table, train
def main():
    data=read_table(ROOT/'games.jsonl')
    path=ROOT/'panel96.jsonl'
    data.update(read_table(path,{'root96':16}))
    identities=set()
    for fname in (ROOT/'games.jsonl', path):
        rows=[json.loads(line) for line in fname.read_text().splitlines()]
        new={r['layout'] for r in rows}
        assert not identities.intersection(new)
        identities.update(new)
        if fname==path:
            assert all(r['rival_channels']==96 for r in rows)
    primary=json.loads((ROOT/'results.json').read_text())
    summary={}
    for lr in (.1,.3,1.):
        for method in ('win8',)+METHODS:
            probs,_=train(data['train'],method,lr)
            if method!='win8':
                prev=primary['methods'][f'{lr}/{method}']['final_probabilities']
                assert np.allclose(probs[:,-1,:].mean(axis=0),prev)
            met=probs@data['train'][:,:,:,0].mean(axis=(0,1))>=primary['training_halfway']
            by_step=met.cumsum(axis=1)>0
            result={'hit_counts':by_step.sum(axis=0).tolist()}
            for k,table in data.items():
                x=table.mean(axis=1)
                scores=np.einsum('na,mac->nmc',probs[:,-1],x)
                result[k]=dict(mean=scores.mean((0,1)).tolist(),vs_uniform_u_ci=interval(scores-x.mean(axis=1),0))
                if lr==.3 and k=='root96':
                    print(method, np.round(result[k]['mean'],4),np.round(result[k]['vs_uniform_u_ci'],4))
            summary[f'{lr}/{method}']=result
    # Extra ablation. The finite training table is fully observable after
    # 24 * 2 * 4 games. Greedy training mean is exact for the train objective.
    best=int(data['train'][:,:,:,0].mean(axis=(0,1)).argmax())
    greedy={k:x[:,:,best,:].mean(axis=(0,1)).tolist() for k,x in data.items()}
    out={'best_train_arm':best,'greedy':greedy,'uniform_root96':data['root96'].mean(axis=(0,1,2)).tolist(),'methods':summary}
    (ROOT/'extra.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()

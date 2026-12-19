"""Generate G6 movement logits strictly from the observing seat's masked history."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from common7 import *
import numpy as np
from zerosum_env.envs.carbon import carbon


def games():
    group=json.loads((PRIOR/'transport.json').read_bytes())
    checks={r['file']:r['sha256'] for r in map(json.loads,gzip.open(PRIOR/'full-leader-games.jsonl.gz'))}
    rows=[]
    for split in SPLITS:
        for r in group[split]:
            rows.append(dict(**r,source='top10',sha256=checks[r['file']],split=split))
    prior=[json.loads(b) for b in gzip.open(PRIOR/'actions.jsonl.gz')]
    layouts=sorted(set(g['layout_sha256'] for g in prior))
    assert len(layouts)==20
    for g in sorted(prior,key=lambda g:(g['seed'],g['players'][0]['sha256'])):
        seat=int(g['players'][1]['sha256']==G6)
        assert g['players'][seat]['sha256']==G6
        layout=g['layout_sha256']
        k=layouts.index(layout)
        rows.append(dict(source='G6',seat=seat,seed=g['seed'],layout=layout,
                         split='train' if k<12 else ('valid' if k<16 else 'test')))
    labels={}
    for i,r in enumerate(rows):
        r['index']=i
        assert labels.setdefault(r['layout'],r['split'])==r['split']
    return rows


def trajectory(r,roots):
    # The model always observes the opposite seat from the labelled agent.
    s=1-r['seat']
    if r['source']=='top10':
        f=next(path/r['file'] for path in roots if (path/r['file']).exists())
        assert digest(f)==r['sha256']
        game=json.loads(gzip.decompress(f.read_bytes()))
        frames=game['steps']
        for t,frame in enumerate(frames[:-1]):
            shared=frame[0]['observation']
            obs=dict(player=s,step=t,players=shared['players'],trees=shared['trees'],
                     carbon=frame[s]['observation']['carbon'],remainingOverageTime=5.)
            yield obs,game['configuration'],frames[t+1][1-s]['action'] or {}
    else:
        g=next(j for j in map(json.loads,gzip.open(PRIOR/'actions.jsonl.gz'))
               if j['seed']==r['seed'] and j['players'][1-s]['sha256']==G6)
        st,env=benchmark.new_game(g['seed'],300)
        for t,(cmd,cash) in enumerate(g['actions_and_post_cash']):
            yield benchmark.observe(st,s,t),env.configuration,cmd[1-s]
            for i,a in enumerate(cmd):
                st[i].action=a
            carbon.compute_next_board(st,env)
            assert [team[0] for team in st[0].observation.players]==cash


def setup(baseline,out,roots):
    global agent,store,files
    agent=load_agent(baseline)
    store,files=out,roots


def extract(row):
    v=agent
    logs=np.zeros((299,10,5),np.float32)
    label=np.full((299,10),-1,np.int8)
    seq=[]
    side=row['seat']
    for t,(obs,cfg,cmd) in enumerate(trajectory(row,files)):
        if not t:
            tracker=v.BeliefTracker(1-side,[q for p in obs['players'] for q in p[1].values()])
            hist=v.HistoryTracker()
        belief,known=tracker.update(obs)
        _,en,opp=v.encode_root_pair(obs,belief,known,hist,cfg)
        syms=v.canonical_syms(opp,side)[:2]
        x=np.stack([v.d4_transform_grid(en,s) for s in syms])
        mv,rc,_=v._NET.forward_batch(x)
        pred=sum(v.invert_sym_logits(mv[i],rc[i],a)[0] for i,a in enumerate(syms))*.5
        for j,(wid,(pos,_,_)) in enumerate(obs['players'][side][2].items()):
            label[t,j]=v.ACT_TO_IDX[cmd.get(wid)]
            logs[t,j]=pred[:,pos]
        # Carbon here is the observer's G6 estimate. Never save the rival view.
        seq.append([obs['players'],np.asarray(belief).tolist(),np.asarray(known,dtype=bool).tolist()])
    assert len(seq)==299
    i=row['index']
    (store/f'{i}.json.gz').write_bytes(gzip.compress(json.dumps(seq).encode(),compresslevel=2,mtime=0))
    np.savez(store/f'{i}.npz',logits=logs,label=label)
    return int((label>=0).sum())


if __name__=='__main__':
    baseline,out,*roots=map(Path,sys.argv[1:])
    tasks=games()
    if not roots:
        raise ValueError('Pass one or more local replay directories')
    out.mkdir(parents=True,exist_ok=True)
    write(out/'manifest.json',tasks)
    with ProcessPoolExecutor(6,initializer=setup,initargs=(baseline,out,roots)) as pool:
        counts=list(pool.map(extract,tasks))
    print(len(tasks),sum(counts))

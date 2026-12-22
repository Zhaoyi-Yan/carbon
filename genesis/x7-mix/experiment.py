"""Paired, fixed-budget simulations. No running performance metrics are printed."""
from tactics import *


def simulate(history,choices):
    M=frozen.M
    i=history[-1]['player']
    origin,known,p,seen=belief(history)
    sim=M.FastCarbonSim({})
    n=8*len(choices)
    initial=[v['players'] for v in history[-7:]]
    ids=sorted(initial[-1][1-i][2])
    result=[]
    for varied in (False,True):
        states=[origin.clone() for _ in range(n)]
        paths=[initial.copy() for _ in states]
        for j in range(6):
            count=n if j else 8
            cmds=orders_for(states[:count],list(range(8))*(count//8),j,known,i,varied)
            if not j:
                first=[[M.STR_TO_DIR[cmd[1-i].get(u)] for u in ids] for cmd in cmds]
            for k,st in enumerate(states):
                actions=cmds[k%count].copy()
                if not j and choices[k//8] is not None:
                    actions[i]=choices[k//8].copy()
                if not st.done:
                    states[k]=sim.step_inplace(st,*actions)
                paths[k].append(frozen.players(states[k]))
        leaves=[]
        for st,path in zip(states,paths):
            crew=path[-1][1-i][2]
            leaf=dict(loc=[crew.get(u,(-1,))[0] for u in ids],
                      metrics=frozen.measures(path[-7:])[[i,1-i]].round(6).tolist())
            if n==16:
                income={u.tid:u.last_abs for u in st.trees}
                leaf['input']=inputs_for_value(path[-7:],income,st.step)[[i,1-i]].tolist()
            leaves.append(leaf)
        result.append(dict(moves=first,leaves=leaves))
    return dict(ids=ids,weights=p.tolist(),seen=seen,paths=result)


def replay(job):
    m,folder=job
    t,i=m['t'],m['side']
    b=Book.public(m,folder)
    h=[view(b,k,i) for k in range(t+1)]
    guess=simulate(h,(None,))
    ref=observed(b,t,i,guess['ids'])
    labels=orders(m,folder)[t][1-i]
    ref['moves']=[frozen.M.STR_TO_DIR[labels.get(u)] for u in guess['ids']]
    return dict(game=m['game'],seed=m['seed'],side=i,t=t,**guess,actual=[ref])


def fork(job):
    m,prefix,arms,initial=job
    t,i=m['t'],m['side']
    def restore():
        b=Book(m['seed'])
        if initial is not None:
            b.s[0].observation.full_carbon=initial
        for cmd,cash in prefix:
            b.append(cmd,cash)
        return b
    b=restore()
    h=[view(b,j,i) for j in range(t+1)]
    choices=[a[0][0][i] for a in arms]
    assert choices[0]!=choices[1] and arms[0][0][0][1-i]==arms[1][0][0][1-i]
    guess=simulate(h,choices)
    targets=[]
    for arm in arms:
        future=restore()
        for cmd,cash in arm:
            future.append(cmd,cash)
        ref=observed(future,t,i,guess['ids'])
        ref['moves']=[frozen.M.STR_TO_DIR[arm[0][0][1-i].get(u)] for u in guess['ids']]
        ref['margin']=round(future.frames[-1][i][0]-future.frames[-1][1-i][0],5)
        targets.append(ref)
    return dict(**m,choices=choices,**guess,actual=targets)


def protocol():
    return dict(commit='ae89f6e295b8e064f3327261a030f3d1ca884f74',policy=K,value=FROZEN,
        previous=sha(OLD/'pairs.jsonl.gz'),parent=sha(PARENT),supplement=sha(ARCHIVE),
        scripts={f:sha(ROOT/f) for f in ['foundation.py','tactics.py','experiment.py']},
        frozen_helpers={k:sha(PREV/k) for k in ['common.py','behavior.py','simulate.py']},
        panels={k:sha(OUT/(k+'.json')) for k in ['maps','roots']},
        methods=['A equal D4 + mean','B tactical mix + weighted mean',
                 'C equal D4 + tail adjustment','D tactical mix + tail adjustment'],
        ablation='same diverse paths with static prior weights and mean; no new rollouts',
        modes=MODES,prior=PRIOR.tolist(),history=HISTORY,switch=SWITCH,evidence=EVIDENCE,
        prior_floor=FLOOR,tail=TAIL,risk_weight=RISK,sim_steps=6,orientations=8,
        forecast='one forecast per independent public map. Coverage of true location at +6, '
                 'weighted modal hit, probability Brier with death token. Higher coverage and hit, lower Brier.',
        actions='paired change in actor cash margin at +20 vs always taking original action. Ties keep original. '
                'Compare B,C,D to A and D to B. Separate main 190 and 45 loss-selected robustness cases.',
        secondary='13 additional G14 archived starts. First distinct intervention, fixed order, same opposing first move. '
                  'Different policies may continue to intervene, so these outcomes remain separate.',
        caution='All primary point directions must improve before claiming simultaneous improvement. '
                'Use 3000 map bootstrap replicates to assess uncertainty. No tuning on results or new training.')


def run(k,folder):
    check()
    assert sha(k)==K
    assert sha(folder/'index.json')==read(GEN/'gx/evidence/sources.json')['sources'][0]['index']
    jobs=cases()
    maps=select_public(folder,jobs)
    write(OUT/'maps.json',maps)
    write(OUT/'roots.json',[m for m,*_ in jobs])
    write(OUT/'protocol.json',protocol())
    with ProcessPoolExecutor(4,initializer=frozen.initialize,initargs=(k,)) as pool:
        short=[pool.submit(fork,job) for job in jobs]
        windows=list(pool.map(replay,[(m,folder) for m in maps],chunksize=3))
        actual=[r.result() for r in short]
    save(OUT/'windows.jsonl.gz',windows)
    save(OUT/'forks.jsonl.gz',actual)
    for r,ref in zip(actual,records(OLD/'pairs.jsonl.gz')):
        for key in ('seed','t','case','panel','side','choices','actual','ids'):
            assert r[key]==ref[key],key
        assert r['paths'][0]['moves']==ref['predictions'][0]['moves']
        for a,b in zip(r['paths'][0]['leaves'],ref['predictions'][0]['leaves']):
            assert a['loc']==b['loc']
            np.testing.assert_allclose(a['metrics'],b['metrics'],atol=1.e-4)
            np.testing.assert_allclose(a['input'],b['input'],atol=1.e-4)
    print('Completed all forecast and decision batches.')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

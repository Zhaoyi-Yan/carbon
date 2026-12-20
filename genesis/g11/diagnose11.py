"""Instrument the unmodified G6 search on archived paired decisions and logged deliveries."""
from common11 import *
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict, Counter
from copy import deepcopy
from zerosum_env.envs.carbon import carbon


def init(path, candidate=None, detail=False):
    global v
    if candidate is None:
        frozen(path)
    else:
        assert digest(path)==candidate
    src=path.read_text()
    def hook(line,after):
        nonlocal src
        assert src.count(line)==1,line
        src=src.replace(line,line+'\n'+after)
    hook('    indices = list(range(len(options)))',"""    if side==_diag_side:
        _probe['initial']=[a for a,_ in options]""")
    hook('        indices = [indices[j] for j in keep]',"""        if side==_diag_side:
            _probe.setdefault('short',[]).append([options[j][0] for j in indices])""")
    if detail:
        hook('    winner = max(range(len(utility)), key=utility.__getitem__)',"""
    if side==_diag_side:
        _probe['root_rank']=[(options[i][0],dict(score=float(utility[j]),threshold=10.,
            prior=float(12*options[i][1]),immediate=float(first[i]),tail=float(score[j])))
            for j,i in enumerate(indices)]
        _probe['root_win']=options[indices[winner if utility[winner]>10. else 0]][0]""")
        hook('    threshold=13. if near else 19.','''
        _probe['ranks']=[(plans[i], dict(
            immediate=float(first[i]),future=float(sum(z[i] for z in voted)/len(voted)),
            tail=float(final[j]),prior=float(11*lp[i]),score=float(score[j]),
            threshold=threshold)) for j,i in enumerate(keep)]''')
        if candidate is not None:
            hook('    score=first[keep]', "    _probe['tasks']=[plans[i] for i in sorted(special)]")
    hook('    states=[_step(board,side,a,b,cfg) for a in plans for b in replies]',"""    _probe['mixed']=list(plans)
    _probe['replies']=replies""")
    hook('    score=first[keep]',"    _probe['deep']=[[plans[j] for j in keep]]")
    hook('        keep=[keep[j] for j in indices]',"        _probe['deep'].append([plans[j] for j in keep])")
    v=benchmark.load_strategy('instrument11',path,source=src.encode())
    v._CLOCK=lambda:0.


def sources():
    for src,archive,logs,control in (
        ('v2',HERE11.parent/'g4/evidence/v2-forks.jsonl.gz',[ROOT/'experiments/orbit-v2/actions.jsonl.gz'],'9a73969d'),
        ('local',PRIOR/'forks.jsonl.gz',[HERE11.parent/'g4/evidence'/b/'actions.jsonl.gz' for b in ('','confirm')],G4),
        ('online',PRIOR/'online-forks.jsonl.gz',[PRIOR/'online.jsonl.gz'],None),
        ('heavy',ARCH/'forks.jsonl.gz',[EIGHT/'actions.jsonl.gz'], '0743a5d3')):
        by=defaultdict(dict)
        for rec in readlog(archive):
            for r in rec.get('roots',[rec]):
                if len(r['branches'])>=2 and r['turn']<=278 and min(len(a['steps']) for a in r['branches'])>=11:
                    by[rec['layout'],rec['seat']][r['turn']]=r['branches']
        for path in logs:
            for game in readlog(path):
                s=game['side'] if control is None else int(game['players'][1]['sha256'].startswith(control))
                roots=by[game['layout_sha256'],s]
                if roots:
                    yield src,game,s,roots
    for game in readlog(TEN/'actions.jsonl.gz'):
        if any(p['sha256']==G6 for p in game['players']):
            yield 'observed',game,int(game['players'][1]['sha256']==G6),{}


def advance(st,env,acts,cash):
    for i,a in enumerate(acts):
        st[i].action=a
    carbon.compute_next_board(st,env)
    assert [p[0] for p in st[0].observation.players]==cash


def compare(obs,env,track,branches):
    s=obs['player']
    v._diag_side=s
    v._probe={}
    v._TRACKER,v._HIST=deepcopy(track)
    v._G11_MEM=None
    v._G4_PREV=None
    v._G4_SKILL.fill(0.)
    picked=v.agent(obs,env.configuration)
    q=v._probe
    costs=[]
    plans=[]
    for b in branches:
        steps=b['steps']
        assert steps[0][0][1-s]==branches[0]['steps'][0][0][1-s]
        plans.append(steps[0][0][s])
        costs.append([round(steps[j][1][s]-steps[j][1][1-s],3) for j in (9,-1)])
    chosen=plans.index(picked) if picked in plans else -1
    info=[]
    for i,a in enumerate(plans):
        early=[q['initial']]+q.get('short',[])
        late=[q['mixed']]+q.get('deep',[])
        stage='selected' if chosen==i else (
            'missing' if a not in early[0] and a not in late[0] else
            'pruned' if a not in early[-1] and a not in late[-1] else 'final')
        info.append(dict(stage=stage,root_depth=sum(a in k for k in early),
                         refine_depth=sum(a in k for k in late),cash=costs[i]))
    extra={}
    if 'ranks' in q:
        extra=dict(picked=picked,task_selected=picked in q.get('tasks',[]),tasks=len(q.get('tasks',[])),
                   cutoff=max([q['ranks'][0][1]['threshold']]+[v['score'] for _,v in q['ranks']]))
        extra['root_win']=q['root_win']
        for item,a in zip(info,plans):
            item['root_rank']=next((r for cmd,r in q['root_rank'] if cmd==a),None)
            item['rank']=next((r for cmd,r in q['ranks'] if cmd==a),None)
            item['task']=a in q.get('tasks',[])
    return dict(chosen=chosen,span=len(branches[0]['steps']),choices=info,**extra)


def distance(p,homes):
    return min(v.RING_DIST[p][q] for q in homes)


def progress(players,s,cmd,w):
    p=players[s][2][w][0]
    q=v.move_pos(p,v.ACT_TO_IDX[cmd.get(w)])
    h=players[s][1].values()
    return distance(p,h)>distance(q,h)


def task(job):
    src,g,s,roots=job
    st,env=benchmark.new_game(g['seed'],300)
    if 'initial' in g:
        st[0].observation.full_carbon=g['initial']
    assert layout(st[0].observation)==g['layout_sha256']
    tr,hist=v.BeliefTracker(s,[p for pl in st[0].observation.players for p in pl[1].values()]),v.HistoryTracker()
    result=[];calls=[];snapshots=[]
    for t,(acts,cash) in enumerate(g['actions_and_post_cash']):
        obs=benchmark.observe(st,s,t)
        if t in roots:
            d=compare(obs,env,(tr,hist),roots[t])
            result.append(dict(source=src,seed=g['seed'],side=s,t=t,**d))
        bel,known=tr.update(obs)
        hist.update(obs['players'],s)
        if src=='observed':
            snapshots.append(obs['players'])
            for w,(p,b,k) in obs['players'][s][2].items():
                if not (90<=t<235 and k=='COLLECTOR' and b>=100 and progress(obs['players'],s,acts[s],w)):
                    continue
                dist=distance(p,obs['players'][s][1].values())
                if dist<2:
                    continue
                calls.append((t,w,dist,b,known.copy()))
        advance(st,env,acts,cash)
        if src=='observed' and calls and calls[-1][0]==t:
            # A history-free refinement rollout uses both views of the
            # hypothesized state. Here we condition on the actual first transition.
            observed=benchmark.observe(st,s,t+1)
            belief,_=deepcopy(tr).update(observed)
            board=v.SimState.from_obs(observed,belief)
            batch=[row for row in reversed(calls) if row[0]==t]
            for _,w,dist,b,mask in batch:
                if w not in board.workers[s]:
                    continue
                result.append((t,w,dist,b,board,mask))
        if src!='observed' and t>=max(roots):
            break
    if src!='observed':
        return result
    logs=g['actions_and_post_cash']
    seen=set();out=[]
    # Only the first qualifying step of a carrier per 8-turn window.
    for t,w,dist,b,board,mask in result:
        if (t//8,w) in seen: continue
        seen.add((t//8,w))
        _,actions=v._g4_future([board],mask,env.configuration,s,1)
        players=snapshots[t+1]
        cmd=logs[t+1][0][s]
        predicted=progress(players,s,actions[s],w)
        actual=progress(players,s,cmd,w)
        u=players[s][2][w]
        p=v.move_pos(u[0],v.ACT_TO_IDX[actions[s].get(w)])
        threat=any(k=='COLLECTOR' and c<=u[1] and v.RING_DIST[p][q]<=1 for q,c,k in players[1-s][2].values())
        event='late'
        for j in range(t+1,t+dist+4):
            player=snapshots[j][s]
            if w not in player[2]:
                event='dead'
                break
            dest=v.move_pos(player[2][w][0],v.ACT_TO_IDX[logs[j][0][s].get(w)])
            if dest in player[1].values():
                event='bank'
                break
        out.append(dict(source=src,seed=g['seed'],side=s,t=t,worker=w,load=b,distance=dist,
            predicted=predicted,actual=actual,same=cmd.get(w)==actions[s].get(w),threat=threat,event=event))
    return out


def summarize(rows):
    summary={}
    for src in ('all','v2','local','online','heavy'):
        sub=[r for r in rows if 'choices' in r and src in ('all',r['source'])]
        eligible=[r for r in sub if r['chosen']>=0]
        counts=Counter()
        for r in eligible:
            picks=r['choices']
            i=r['chosen']
            winner=max(picks,key=lambda p:p['cash'][1])
            counts[winner['stage']]+=1
            diff=[a-b for a,b in zip(winner['cash'],picks[i]['cash'])]
            if min(diff)>0 and diff[-1]>=100:
                counts['clear_'+winner['stage']]+=1
        summary[src]=dict(n=len(sub),comparable=len(eligible),**counts)
    observed=[r for r in rows if r['source']=='observed']
    for name,rs in [('observed',observed),('expected_return',[r for r in observed if r['predicted']])]:
        data=Counter()
        for r in rs:
            data['exact']+=r['same']
            data['advance' if r['actual'] else 'pause']+=1
            data[('advance_' if r['actual'] else 'pause_')+r['event']]+=1
            if r['threat'] and not r['actual']:data['unsafe_pause']+=1
        summary[name]=dict(n=len(rs),**data)
    return summary


if __name__=='__main__':
    out=Path(sys.argv[1])
    if '--verify' in sys.argv:
        assert summarize(readlog(out/'probes.jsonl.gz'))==json.loads((out/'diagnosis.json').read_bytes())
    else:
        with ProcessPoolExecutor(7,initializer=init,initargs=(Path(sys.argv[2]),)) as pool:
            rows=[r for batch in pool.map(task,sources()) for r in batch]
        packed(out/'probes.jsonl.gz',rows)
        write(out/'diagnosis.json',summarize(rows))
        print(summarize(rows))

"""Visible-frame summaries for a replay-only test. No fitting or new simulation."""
from pathlib import Path
import sys
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE/'evidence'
GEN = HERE.parent
MIX = GEN/'x7-mix'
FORWARD = GEN/'x7-forward'
sys.path.insert(0,str(MIX))
import tactics
from foundation import read, write, sha, records, D, fleet, Book, view, frozen, K, full_layout
from source import open_game

SPLIT = FORWARD/'evidence/split.json'
PUBLIC = MIX/'evidence/maps.json'
TRAJ = MIX/'evidence/windows.jsonl.gz'
WINDOWS = ((2,0),(10,0),(20,0),(30,0),(20,2),(20,6))
LABELS = ['recent2','past10','past20','past30','past20_skip2','past20_skip6']
EVENTS = ['deposit100','pressure','capture40','tree','hire','expose60']
AMOUNTS = ['bank','net']
N = 64
TIE = 0.25
SEED = 221231
HISTORY = (10,16,20,30)


def near(q, sites):
    return min((D[q][b] for b in sites),default=16)


def board(players,i,t):
    """Current published players only. No previous positions, IDs, hidden map or action."""
    out = [t/65, int(t>=250)]
    for k in (i,1-i):
        p,f = players[k],players[1-k]
        money,bases,w,trees = p
        home,away = list(bases.values()),list(f[1].values())
        cars,foes = list(fleet(p).values()),list(fleet(f).values())
        cargo = [(near(q,home),c) for q,c in cars if c>0]
        out.extend([min(120,money)/65,len(w)/3,(len(w)-len(cars))/1.5,len(trees)/4,
                    sum(age>=44 for q,age in trees.values())/2,
                    sum(c for d,c in cargo)/180,sum(c for d,c in cargo if d<=2)/120,
                    sum(c for d,c in cargo if 3<=d<=6)/150,
                    sum(c>=60 for d,c in cargo)/2,
                    sum(c>=60 and any(a<=c and D[q][x]<=2 for x,a in foes) for q,c in cars)/1.5,
                    sum(c<=10 and near(q,away)<=1 for q,c in cars),
                    sum(c<=10 and 2<=near(q,away)<=4 for q,c in cars)/2,
                    sum(c<=10 and any(a>=40 and D[q][x]<=3 for x,a in foes) for q,c in cars)/2,
                    sum(role=='PLANTER' and near(q,[x for x,a in f[3].values()])<=2
                        for q,c,role in w.values())/1.5])
    return out+[np.clip((players[i][0]-players[1-i][0])/500,-1,1)]


def change(prev,now,i):
    """Past tendencies from surviving worker transitions and visible roster changes."""
    p,f = prev[i],prev[1-i]
    z = now[i]
    home,away = list(p[1].values()),list(f[1].values())
    foes = list(fleet(f).values())
    # loaded opportunities, homeward moves, unloads, heavy unloads, pressure,
    # pursuit chances and advances, heavy hazards and exposures, planting and recruitment.
    x = [0]*11
    x[4] = int(any(c<=10 and near(q,away)<=1 for q,c in fleet(z).values()))
    x[9] = len(set(z[3])-set(p[3]))
    x[10] = len(set(z[2])-set(p[2]))
    for u,(q,c) in fleet(p).items():
        if u not in z[2]:
            continue
        pos = z[2][u][0]
        assert D[q][pos]<=1
        if c>0:
            x[0]+=1
            x[1]+=int(near(pos,home)<near(q,home))
            x[2]+=int(pos in home)
            x[3]+=int(pos in home and c>=60)
        if c<=10:
            prey = [b for b,v in foes if v>=40]
            if near(q,prey)<=4:
                x[5]+=1
                x[6]+=int(near(pos,prey)<near(q,prey))
        if c>=60:
            threats = [b for b,v in foes if v<=c]
            if near(q,threats)<=2:
                x[7]+=1
                x[8]+=int(pos not in home and near(pos,threats)<=1)
    return x


def history(counts,h):
    n,back,paid,big,press,attempt,seek,danger,risk,grow,hire = counts
    # Small fixed pseudo-counts; all comparisons use the same scales.
    return [(back+3)/(n+6)/.25,(big+1)/(paid+2)/.3,paid/h/.4,press/h/.4,
            (seek+2)/(attempt+4)/.25,(risk+1)/(danger+4)/.25,grow/h/.25,hire/h/.25]


def outcomes(book,t,i,future):
    bank = book.diff(t,6,i,'bank')
    capture = False
    for j in range(t,t+6):
        for u,(_,load) in fleet(book.frames[j][1-i]).items():
            if load>=40 and book.flows[j][u][:2]==('carry',i):
                capture = True
    return [bank>=100,future[4]>=2,capture,future[9]>0,future[10]>0,future[8]>0,
            bank,book.diff(t,6,i,'net')]


def extract(job):
    m,g = job
    if m['split']=='local':
        cells = Book(m['seed']).s[0].observation.full_carbon
    else:
        import gzip
        cells = json.loads(gzip.decompress((g/m['source']).read_bytes()))['steps'][0][0]['observation']['full_carbon']
    assert m['layout']==full_layout(cells)
    b = open_game(job)
    rows = []
    for i in (0,1):
        changes = np.array([change(p,z,i) for p,z in zip(b.frames,b.frames[1:])],dtype=int)
        cum = np.vstack((np.zeros((1,11),int),np.cumsum(changes,axis=0)))
        for t in range(30,m['turns']-5,20):
            h = [history(cum[t-lag]-cum[t-lag-length],length) for length,lag in WINDOWS]
            rows.append(([m['game'],i,t],board(b.frames[t],i,t),h,outcomes(b,t,i,cum[t+6]-cum[t])))
    return rows


def logweights(history):
    """Reuse X7 Mix's frozen past-action likelihood filter and existing paths."""
    M = frozen.M
    t,i = len(history)-1,history[-1]['player']
    track = M.ExactMapTracker(i,{})
    states,planes = [],[]
    for j,v in enumerate(history[:-1]):
        assert 'full_carbon' not in v and j==v['step'] and v['player']==i
        carbon = track.update(v)
        if j<t-30:
            continue
        s = M.SimState.from_obs(v,carbon_override=carbon.tolist(),prev_obs=history[j-1] if j else None)
        states.append(s)
        planes.append(M.fast_encode_state_v10(s,1-i,track.known,{}))
    assert len(planes)==30 and history[-1]['step']==t
    filters = [tactics.StyleFilter() for _ in HISTORY]
    for j,(s,(logits,_)) in enumerate(zip(states,tactics.logits_for(planes,[0]*30,1))):
        meta = tactics.preferences(s,1-i)
        workers = history[s.step+1]['players'][1-i][2]
        for length,f in zip(HISTORY,filters):
            if j>=30-length:
                f.observe(meta,logits,workers)
    return [f.weights() for f in filters]


def reweight(job):
    m,g = job
    b = Book.public(m,g)
    return logweights([view(b,t,m['side']) for t in range(m['t']+1)])


def roster():
    rows = read(SPLIT)+read(PUBLIC)
    assert len({m['game'] for m in rows})==len(rows)==1107
    parts = [[x for x in rows if x['split'] in s] for s in [('public','check'),('extra',),('local',)]]
    for key in ('seed','layout'):
        sets = [set(m[key] for m in p) for p in parts]
        assert all(not (a&b) for j,a in enumerate(sets) for b in sets[j+1:])
    return rows


def protocol():
    return dict(commit='a389935da38f7f832aacbccc2e014328f23c503d',reference=['public','check'],
      targets=['extra','local'],sources={str(f.relative_to(GEN)):sha(f) for f in
      (SPLIT,PUBLIC,TRAJ,MIX/'tactics.py',MIX/'scoring.py',GEN/'x7-economy/ledger.py')},
      scripts={f:sha(HERE/f) for f in ('history.py','score.py')},policy=K,
      sample='both sides of uninterrupted games, step 30 through T-6 every 20 turns; forecast next six',
      summary='equal weight per map, same maps for all windows; 3000 paired map resamples',
      neighbors=N,match='current public board summary, closest distinct games excluding both target versions',
      reweight='within those same boards, 25% uniform + 75% exp(-squared distance / 8) by visible style',
      events=EVENTS,amounts=AMOUNTS,windows=WINDOWS,methods=LABELS,history_filter=HISTORY,
      primary='20 vs current on extra replay maps: mean six-event Brier. Replicate on local. '
              'Require lower error and upper paired 95% limit below 0 on both; compare vs 2-turn and stale history.',
      secondary='10 and 30, separate events, bank and net MAE, replay map and opponent subgroups. '
                'Same eight archived paths with fixed vs history weights: +6 worker Brier and top hit.',
      seed=SEED, caveat='No rollouts, fitting, action labels as inputs, tuning on results or deployment.')


def build(sparse,latest,extra,policy):
    assert __debug__ and sha(policy)==K
    assert sha(TRAJ)==read(MIX/'evidence/frozen.json')['samples']
    write(OUT/'protocol.json',protocol())
    folders = dict(public=sparse,check=latest,extra=extra)
    local = {}
    jobs = []
    for m in roster():
        if m['split']=='local':
            src = m['source']
            if src not in local:
                local[src] = list(records(GEN/src))
            r = local[src][m['index']]
            assert r['seed']==m['seed'] and r['status']=='completed'
            assert [p['sha256'] for p in r['players']]==m['versions']
            g = r['actions_and_post_cash']
        else:
            g = folders[m['split']]
        jobs.append((m,g))
    with ProcessPoolExecutor(5) as pool:
        rows = [x for group in pool.map(extract,jobs,chunksize=4) for x in group]
    with ProcessPoolExecutor(4,initializer=frozen.initialize,initargs=(policy,)) as pool:
        w = np.array(list(pool.map(reweight,[(m,extra) for m in read(PUBLIC)],chunksize=4)))
    ref = np.array([x['weights'] for x in records(TRAJ)])
    np.testing.assert_allclose(w[:,1],ref,atol=1e-5)
    idx,x,h,y = (np.array(z) for z in zip(*rows))
    dest = OUT/'samples.npz'
    if dest.exists():
        with np.load(dest) as old:
            for k,v in dict(idx=idx,x=x,h=h,y=y,w=w).items():
                np.testing.assert_allclose(old[k],v,atol=1e-6)
    else:
        np.savez_compressed(dest,idx=idx,x=x,h=h,y=y,w=w)
    print('Complete. Continuous archives processed and 16-turn replay check passed.')


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))

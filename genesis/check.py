"""Replay stored actions through both engines, no state reset between turns."""
import concurrent.futures
import gzip
import json
from pathlib import Path
import sys
import time
from simulator import Kernel, STATE, pack, orders, np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import benchmark
benchmark.configure_engine()
from zerosum_env.envs.carbon import carbon


def compare(a, b):
    for k in STATE.names:
        x, y = a[k], b[k]
        if k=='unit':
            for s in (0,1):
                n = int(a['count'][s])
                if not np.array_equal(x[s,:n],y[s,:n]):
                    return f'unit {s} {x[s,:n].tolist()} vs {y[s,:n].tolist()}'
        elif k=='tree':
            n = int(a['nt'])
            if not np.array_equal(x[:n],y[:n]):
                return f'tree {x[:n].tolist()} vs {y[:n].tolist()}'
        elif not np.array_equal(x,y):
            return f'{k} {x[x!=y]} vs {y[x!=y]}' if np.ndim(x) else f'{k} {x} vs {y}'


def match(task):
    folder, data = task
    engine = Kernel(folder)
    st, env = benchmark.new_game(data['seed'], 300)
    obs = st[0].observation
    sim = pack(obs.players, obs.full_carbon, 0)
    t0 = time.perf_counter()
    for t, (act, cash) in enumerate(data['actions_and_post_cash'],1):
        a = orders(obs.players,act)
        engine.advance(sim,a)
        for player, action in zip(st,act):
            player.action = action
        carbon.compute_next_board(st,env)
        obs = st[0].observation
        ref = pack(obs.players,obs.full_carbon,t)
        ref['done'] = sum(1<<i for i,p in enumerate(obs.players) if not p[2] and not p[3] and p[0]<30)
        err = compare(sim[0],ref[0])
        if err or list(ref[0]['cash'])!=cash:
            raise RuntimeError((data['seed'],t,err or 'interpreter differs from recorded cash'))
    assert t==299 and list(sim[0]['cash'])==data['cash']
    return dict(seed=data['seed'], seat=next(i for i,p in enumerate(data['players']) if 'V2' in p['name']),
                steps=t, cash=data['cash'], seconds=time.perf_counter()-t0)


def speed(folder, data):
    kernel = Kernel(folder)
    st,env = benchmark.new_game(data['seed'],300)
    for act,_ in data['actions_and_post_cash'][:160]:
        for p,a in zip(st,act):
            p.action=a
        carbon.compute_next_board(st,env)
    obs = st[0].observation
    board = pack(obs.players,obs.full_carbon,160)
    action = orders(obs.players,data['actions_and_post_cash'][160][0])
    results=[]
    for n in (256,4096,16384,65536):
        a = np.repeat(action,n,axis=0)
        clone = np.repeat(board,n)
        times = []
        for _ in range(5):
            clone[:] = board
            start = time.perf_counter()
            kernel.advance(clone,a)
            times.append(time.perf_counter()-start)
        results.append(dict(batch=n, buffers_mib=(clone.nbytes+a.nbytes)/2**20,
                            median_steps_s=int(n/np.median(times))))
    return results


if __name__=='__main__':
    folder = Path(sys.argv[1])
    records = [json.loads(b) for b in gzip.open(ROOT/'experiments/orbit-v2/actions.jsonl.gz')]
    if len(sys.argv)>2:
        records=records[:int(sys.argv[2])]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        matches = list(pool.map(match, ((folder,row) for row in records)))
    result=dict(games=matches, transitions=sum(g['steps'] for g in matches),
                state_bytes=STATE.itemsize, speed=speed(folder,records[0]))
    (folder/'kernel.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['transitions'],result['speed'])

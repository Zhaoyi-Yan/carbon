"""Run the published single-file agents in isolated arena processes. No live standings."""
from core import *
from build import CANDIDATE
import arena,subprocess,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
FOES=['X8-safe','Tingchao','PPO-v373-net']
NAME='X10'
TARGETS={NAME:CANDIDATE,FOES[0]:Path(os.environ.get('X8_PATH',R.parent/'gx8/release/yan-QQ-X8-safe.py')),
         FOES[1]:Path(os.environ.get('K_PATH',R.parent/'gx4/rivals/Tingchao.py')),FOES[2]:PARENT}
def make():
    assert subprocess.check_output(['git','rev-parse',TAG+'^{}'],cwd=HERE,text=True).strip()==REV
    spec=read(E/'plan.json')
    checks=read(E/'checks.json')
    delivery=read(E/'delivery.json')
    assert checks['sha256']==delivery['sha256']==sha(CANDIDATE)
    assert checks['calls_over_1s']==0 and checks['init_sec']<20 and delivery['bytes']<10_000_000
    hashes={k:sha(v) for k,v in TARGETS.items()}
    assert [hashes[k] for k in FOES]==[X8,K,MODEL]
    rows=[m for m in spec['maps'] if m['split']=='arena']
    assert len({m['layout'] for m in spec['maps']})==346
    schedule=[]
    for j,foe in enumerate(FOES):
        jobs=[dict(foe=foe,seat=k,seed=m['seed'],layout=m['layout']) for m in rows[:10 if j==2 else 5] for k in range(2)]
        random.Random(32904241+j).shuffle(jobs)
        for job in jobs:schedule.append(dict(index=len(schedule),**job))
    return dict(plan=sha(E/'plan.json'),hashes=hashes,script=sha(Path(__file__)),jobs=5,schedule=schedule)
def result(job):
    return R/'arena'/('%02d.json'%job['index'])
def run(job):
    f=result(job)
    if f.exists():
        g=read(f)
        assert g['seed']==job['seed'] and g['players'][job['seat']]['name']==NAME
        return
    plan=read(E/'schedule.json')
    players=[NAME,job['foe']][::1-2*job['seat']]
    seats=arena.parse_strategies([f'{k}={TARGETS[k]}' for k in players])
    assert all(p.sha256==plan['hashes'][p.name] for p in seats)
    record=arena.run_game((seats,job['seed'],300,True))
    with f.with_suffix('.part').open('w') as fp:json.dump(record,fp,separators=(',',':'),allow_nan=False)
    f.with_suffix('.part').replace(f)
def main():
    (R/'arena').mkdir(exist_ok=True)
    spec=make();save(E/'schedule.json',spec)
    with ProcessPoolExecutor(spec['jobs'],mp_context=mp.get_context('spawn')) as pool:
        for foe in FOES:
            list(pool.map(run,[j for j in spec['schedule'] if j['foe']==foe]))
    assert all(result(j).exists() for j in spec['schedule'])
    with gzip.GzipFile(filename=str(E/'games.jsonl.gz'),mode='wb',mtime=0) as out:
        for job in spec['schedule']:out.write(result(job).read_bytes()+b'\n')
    print('Three matches closed')
if __name__=='__main__':main()

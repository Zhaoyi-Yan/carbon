"""Freeze all maps and opponents before reinforcement or any new-map comparisons."""
from common10 import *
sys.path.insert(1,str(HERE10.parent/'g9'))
import arena9

TEST=random.Random(95376331).sample(range(100_000_000,2_100_000_000),20)
FULL=random.Random(11057331).sample(range(100_000_000,2_100_000_000),8*STAGES)
STYLES=['self','self','self','self','harvest','harvest','pursuit','pursuit']


def freeze(folder,paths):
    check(paths)
    raw=json.loads((folder/'manifest.json').read_bytes())
    training=[i for i,g in enumerate(raw) if g['split']=='train']
    random.Random(79119).shuffle(training)
    pool=[]
    for j in range(STAGES):
        jobs=[]
        for k,opponent in enumerate(HASH):
            for z in range(2):
                n=training[j*8+k*2+z]
                for side in (0,1):
                    jobs.append(dict(opponent=opponent,side=side,seed=raw[n]['seed'],index=n,
                                     start=100+z*63+3*j,end=140+z*63+3*j))
        for k,opponent in enumerate(STYLES):
            for side in (0,1):
                jobs.append(dict(opponent=opponent,side=side,seed=FULL[j*8+k],index=None,start=0,end=299))
        random.Random(530029+j).shuffle(jobs)
        pool.append(jobs)
    arena9.SEEDS=TEST
    excluded=arena9.HERE9
    try:
        arena9.HERE9=HERE10
        layouts=arena9.fresh(folder)
    finally:
        arena9.HERE9=excluded
    fullmaps=[layout(benchmark.new_game(i,300)[0][0].observation) for i in FULL]
    assert len(set(fullmaps+layouts))==len(FULL)+20
    assert not set(fullmaps+layouts)&{g['layout'] for g in raw}
    assert not set(TEST+FULL)&{g['seed'] for g in raw}
    for p in (ARCH/'schedule.json',HERE10.parent/'g8/evidence/schedule.json'):
        assert not set(fullmaps+layouts)&set(json.loads(p.read_bytes())['layouts'])
    assert not set(layouts)&{g['layout_sha256'] for g in readlog(ARCH/'actions.jsonl.gz')}
    spec=dict(baselines=HASH,tags=TAGS,train=pool,full_layouts=fullmaps,seeds=TEST,layouts=layouts,
              opponents=['G6','G4'],criterion='both opponents separately: 40 full, >=27 wins, >10 each seat, >=15 positive maps, positive mean, no G10 slow steps',
              jobs=8,manifest=digest(folder/'manifest.json'),rounds=STAGES,select='last reinforcement update, no test-based selection')
    out=folder/'protocol.json'
    if out.exists():
        assert spec==json.loads(out.read_bytes())
    else:
        write(out,spec)


if __name__=='__main__':
    freeze(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))

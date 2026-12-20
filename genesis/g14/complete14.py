"""Keep the original panel intact. Add the next random map for matched accounting."""
import arena14
from arena14 import *
import economy10


def panel(folder):
    spec=json.loads((folder/'schedule.json').read_bytes())
    original=json.loads((folder/'results.json').read_bytes())
    assert not original['passed']
    missing={r['seed'] for k in spec['opponents'] for r in original[k]['rows'] if not r['full']}
    assert len(missing)==1
    extra=random.Random(142631079).sample(range(100_000_000,2_100_000_000),21)
    assert extra[:-1]==spec['seeds']==MAPS14
    maps=[n for n in extra if n not in missing]
    assert len(maps)==20
    old=arena14.SEEDS
    try:
        arena14.SEEDS=maps
        layouts=fresh()
    finally:
        arena14.SEEDS=old
    assert layouts[-1] not in spec['layouts']
    return dict(maps=maps,skip=sorted(missing),supplement=extra[-1],layout=layouts[-1],
                original={p:digest(folder/p) for p in ('schedule.json','results.json','actions.jsonl.gz')},
                candidate=spec['candidate'],baselines=spec['baselines'],jobs=4,
                reason='One map with early draws. Additional panel for 20 paired maps, no change to primary result.')


def play_more(folder,paths):
    players,spec=freeze(folder,paths)
    p=panel(folder)
    path=folder/'supplement.json'
    if path.exists():assert p==json.loads(path.read_bytes())
    else:write(path,p)
    jobs=[((players['G14'],players[opp])[::1-2*s],p['supplement'],300,True)
          for opp in spec['opponents'] for s in (0,1)]
    with ProcessPoolExecutor(p['jobs'],mp_context=mp.get_context('spawn')) as pool:
        games=list(pool.map(run_game,jobs))
    packed(folder/'supplement.jsonl.gz',games)


def logs(folder):
    p=panel(folder)
    assert p==json.loads((folder/'supplement.json').read_bytes())
    extra=readlog(folder/'supplement.jsonl.gz')
    assert len(extra)==4
    for g in extra:
        assert g['seed']==p['supplement'] and g['layout_sha256']==p['layout']
    orig=readlog(folder/'actions.jsonl.gz')
    assert len(orig)==80
    games=[]
    for i,opp in enumerate(('G6','G4')):
        block=[g for g in orig[i*40:i*40+40] if g['seed'] not in p['skip']]+extra[i*2:i*2+2]
        assert len(block)==40
        for j,g in enumerate(block):
            assert g['players'][j%2]['sha256']==p['candidate']['sha256'] and g['players'][1-j%2]['sha256']==HASH[opp]
            assert g['seed']==p['maps'][j//2]
        games+=block
    return games


def recompute(folder,verify):
    games=logs(folder)
    spec=json.loads((folder/'supplement.json').read_bytes())
    sha=spec['candidate']['sha256']
    old=json.loads((folder/'results.json').read_bytes())
    new={}
    for i,opp in enumerate(('G6','G4')):
        kept=[r for r in old[opp]['rows'] if r['counted']]
        for g in games[40*i+38:40*i+40]:
            kept.append(audit((g,sha,HASH[opp])))
        new[opp]=summarize(kept)
    if verify:assert json.loads(json.dumps(new))==json.loads((folder/'paired.json').read_bytes())
    else:write(folder/'paired.json',new)
    assert all(new[opp]['summary']['paired']['n']==40 for opp in ('G4','G6'))
    with TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        write(tmp/'schedule.json',spec)
        packed(tmp/'actions.jsonl.gz',games)
        econ=economy10.compute(tmp)
    if verify:assert econ==json.loads((folder/'economy.json').read_bytes())
    else:write(folder/'economy.json',econ)
    print('Reconciled 20 paired maps per opponent, including the supplemental map.')


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--verify' not in sys.argv and '--report' not in sys.argv:
        play_more(folder,list(map(Path,sys.argv[2:4])))
    recompute(folder,'--verify' in sys.argv)

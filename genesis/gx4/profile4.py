"""One fresh process per fixture, including a masked late game and the old cash probe."""
from pathlib import Path
import json
import sys
import time
from statistics import mean
from bundle4 import HERE
sys.path.insert(1, str(HERE.parent/'kunlun'))
import opening
from shared import benchmark, digest, write
from profile_memory import snapshot


def probe(path, seat):
    mod = benchmark.load_strategy('x4_probe', path, source=path.read_bytes())
    st, env = benchmark.new_game(opening.PROBE, 300)
    log = opening.origin()['actions_and_post_cash']
    for t in range(10):
        obs = benchmark.observe(st, seat, t)
        a = mod.agent(obs, env.configuration)
        benchmark.validate_actions(a, obs.players[seat])
        if t < 9:
            acts, cash = log[t]
            assert opening.advance(st, env, acts) == cash
    acts = log[9][0]
    acts[seat] = a
    after = opening.advance(st, env, acts)
    return dict(seed=opening.PROBE, turn=9, seat=seat, action=a, cash=after[seat])


def check(path, fixture, smoke):
    result = dict(strategy=path.name, sha256=digest(path), fixture_sha256=digest(fixture))
    with fixture.open() as stream:
        result['fixture'], cfg = json.loads(next(stream))
        t = time.perf_counter()
        mod = benchmark.load_strategy('x4_fixture', path, source=path.read_bytes())
        result.update(load_s=time.perf_counter()-t, loaded=snapshot())
        times, hits, depths = [], [], []
        for i, line in enumerate(stream):
            if smoke and i not in (0, 1, 12, 52, 125, 214, 249, 286, 295, 298):
                continue
            obs = json.loads(line)
            t = time.perf_counter()
            a = mod.agent(obs, cfg)
            times.append(time.perf_counter()-t)
            benchmark.validate_actions(a, obs['players'][obs['player']])
            if hasattr(mod, '_RUNTIME') and not hasattr(mod, '_G4_TRACE'):
                stats = mod._RUNTIME['last_stats']
                hits.append(stats.get('x4_hits', 0))
                depths.append(stats.get('d_reached', 0))
    result.update(end=snapshot(), steps=len(times), max_ms=1000*max(times), mean_ms=1000*mean(times),
                  slow=sum(t > 1 for t in times), search=getattr(mod, '_G4_TRACE', None))
    if hits:
        result.update(cached=sum(hits), depth=sum(depths))
        if path.stem.endswith('-E'):
            assert sum(hits) > 0
    if not smoke:
        assert len(times) == 299 and result['load_s'] < 20 and result['end']['peak_mib'] < 512
        assert result['slow'] == 0, result
    if path.stem in ('A', 'Genesis-X4-A'):
        result['probe'] = [probe(path, s) for s in (0, 1)]
    return result


if __name__ == '__main__':
    path, fixture = map(Path, sys.argv[1:3])
    res = check(path, fixture, '--smoke' in sys.argv)
    if '--smoke' in sys.argv:
        print(res)
    else:
        write(Path(sys.argv[3]), res)

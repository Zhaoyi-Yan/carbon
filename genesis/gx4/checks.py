"""Regression checks for faults that a noisy full-game win rate can conceal."""
from tournament import (HERE, candidate, DEV, FINAL, FOE, PRE, matches, read, digest,
                        locked, combine, winner, arena11)
from pathlib import Path
from types import SimpleNamespace
import sys
import json
import numpy as np


def load(path):
    return arena11.benchmark.load_strategy('test_'+path.stem.replace('-', '_'), path, source=path.read_bytes())


def western(v):
    cfg = v.DEFAULT_CFG
    b = v.SimState(9, [0.]*225, [79.79, 19.79], [{'a': 0, 'b': 100}, {'c': 26, 'd': 112}],
                   [{'p': [13, 0., 'PLANTER']}, {'q': [22, 0., 'PLANTER']}], [{}, {}])
    opts, lp = [dict(a='RECPLANTER', b='RECPLANTER')], [0.]
    safe = v._x4_reserve(b, 0, opts, lp, cfg, 290)
    assert safe and all(len(opts[i]) == 1 for i in safe)
    indices = v._x4_keep(list(range(5)), [0, 1], {4})
    assert indices == [0, 4]
    dead = b.copy()
    dead.cash[0] = 19.79
    assert v._x4_recovery([dead, b], 0, cfg, [50., -25.]).tolist() == [0., 455.]
    p = np.array([.6, .4])
    mat = np.array([[20., -100.], [20., 50.], [-5., 50.]])
    gain = v._x4_matrix(mat, p)
    assert gain[0] == 0 and gain[1] > gain[2]
    np.testing.assert_allclose(gain, v._x4_matrix(mat[:, ::-1]+500., p[::-1]))
    # Two workers of equal load enter the same base from opposite sides.
    b.step = 298
    b.workers[0] = {'x': [1, 36., 'COLLECTOR'], 'y': [14, 36., 'COLLECTOR']}
    obs = dict(player=0, step=298, players=b.to_players())
    a = v._x4_close(obs, cfg, dict(a='RECPLANTER'))
    assert a == {'x': 'LEFT', 'y': 'RIGHT'}
    final = v.step_state(b, a, {}, cfg)
    assert abs(final.cash[0] - b.cash[0] - 72.) < .01
    b.workers[0]['y'][0] = 12
    assert abs(v._x4_realizable(b, 0, cfg, 1) - 96.) < .01
    b.carbon[21] = 100.
    b.trees[0]['t'] = [20, 49]
    before = v._x4_realizable(b, 0, cfg, 10)
    b.trees[0]['t'][1] = 50
    assert before > v._x4_realizable(b, 0, cfg, 10)
    return dict(cash_guard=True, one_versus_two=True, payoff_equivariance=True,
                shared_deposit=True, unreachable=True, tree_expiry=True)


def eastern(v, fixture):
    with fixture.open() as stream:
        _, cfg = json.loads(next(stream))
        obs = [json.loads(line) for i, line in enumerate(stream) if i in (50, 135, 240)]
    batch = [v.SimState.from_obs(ob) for ob in obs]
    n = len(batch)
    bot = SimpleNamespace(cfg=cfg, _x4_cache={}, _x4_hits=0, _check_clock=lambda _: None, rollout_net=v._NET_ROLL)
    xs = v.fast_encode_batch_v10(batch*2, [0]*n+[1]*n, v._ONES_KNOWN, cfg)
    mw, _, mb, *_ = bot.rollout_net.forward(xs, need_value=False)
    own = np.stack([v.encode_state_v10(st, 0, known_mask=v._ONES_KNOWN, cfg=cfg) for st in batch])
    np.testing.assert_array_equal(xs[:n], own)
    logits, _, hires, *_ = bot.rollout_net.forward(own, need_value=True)
    bot._x4_cache = {id(st): (st, st.step, 0, logits[k], hires[k]) for k, st in enumerate(batch)}
    cached = dict(bot._x4_cache)
    w, b = v._x4_policies(bot, batch, 0)
    assert bot._x4_hits == n and not bot._x4_cache
    np.testing.assert_allclose(w, mw, atol=1.e-4, rtol=1.e-5)
    np.testing.assert_allclose(b, mb, atol=1.e-4, rtol=1.e-5)
    bot._x4_cache = cached
    batch[0].step += 1
    v._x4_policies(bot, batch, 0)
    assert bot._x4_hits == n and not bot._x4_cache
    return dict(equal_inputs=True, rejected_stale=True, max_worker_error=float(np.max(abs(mw-w))),
                max_hire_error=float(np.max(abs(mb-b))))


def decisions():
    def opponent(n, margin):
        return dict(summary=dict(paired=dict(n=n, wins=n//2, draws=0)),
                    rows=[dict(counted=True, margin=margin)]*n,
                    pairs=[[k, margin, margin] for k in range(n//2)])
    assert [len(jobs) for jobs in [matches((*PRE, FOE), DEV), matches(['AB'], DEV), matches(['E'], FINAL)]] == [108, 20, 80]
    assert not set(sum(DEV.values(), [])) & set(sum(FINAL.values(), []))
    table = {name: {k: opponent(len(seeds)*2, m) for k, seeds in DEV.items()}
             for name, m in zip((*PRE, 'ABC'), (0, 1, -1, -2, 3, 4))}
    rule = combine(table)
    assert rule['passed'] == 'A' and rule['diagnostic'] and winner(table, rule) == 'E'
    table['C'] = table['A']
    assert combine(table)['tested'] == 'AC'
    return dict(singleton=True, independent_holdout=True, diagnostic_exclusion=True)


if __name__ == '__main__':
    folder, fixture = map(Path, sys.argv[1:])
    report = dict(schedule=digest(folder/'schedule.json'), schedule_checks=decisions(),
                  modules=western(load(candidate(folder, 'ABC'))),
                  cache=eastern(load(candidate(folder, 'E')), fixture))
    locked(folder/'checks.json', report)
    print(report)

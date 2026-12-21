"""Small invariants for the learned policy, liquidity intervention and paired selection."""
from match5 import HERE, path, arena, TEST, POOL, DEV, FINAL, SEEDS, comparison, choose, gate
from learn5 import fit
from pathlib import Path
import json
import numpy as np
import sys
import gzip


def invariants():
    assert len(set(SEEDS)) == 20 and not set(sum(DEV.values(), [])) & set(sum(FINAL.values(), []))
    assert len(arena.matches(POOL, DEV)) == 50 and len(arena.matches(['G'], FINAL)) == 40
    old = arena.read(HERE.parent/'gx4/evidence/results.json')['screen']
    test = comparison(old['C'], old['X2'])['opponents'][TEST[-1]]
    assert test['common_maps'] == 4 and test['points_gain'] == 1
    a = {'G': old['A'], 'T': old['B'], 'R': old['C'], 'P': old['E']}
    copies = {n: dict(qualifies=False) for n in a}
    assert choose(a, copies)['diagnostic']
    copies['T']['qualifies'] = True
    assert choose(a, copies)['chosen'] == 'T'
    s = dict(paired=dict(n=20, wins=14, mean=50.), seats=[dict(wins=6), dict(wins=8)],
             positive_maps=8, times=[dict(slow=0)])
    assert gate(s, True)
    s['times'][0]['slow'] = 1
    assert not gate(s, True)


def run(out):
    invariants()
    model = fit()[1]
    assert model == arena.read(HERE/'evidence/prototypes.json')
    file = path(out, 'GTRP')
    m = arena.arena11.benchmark.load_strategy('all5', file, source=file.read_bytes())
    g = next(d for d in map(json.loads, gzip.open(HERE.parent/'gx4/evidence/holdout.jsonl.gz'))
             if d['seed'] == 1427637302 and d['players'][1]['name'] == 'E')
    st, env = arena.arena11.benchmark.new_game(g['seed'], 300)
    from zerosum_env.envs.carbon import carbon
    for actions, cash in g['actions_and_post_cash'][:100]:
        for i, action in enumerate(actions):
            st[i].action = action
        carbon.compute_next_board(st, env)
        assert [p[0] for p in st[0].observation.players] == cash
    obs = arena.arena11.benchmark.observe(st, 1, 100)
    sim = m.SimState.from_obs(obs)
    from types import SimpleNamespace
    pretend = SimpleNamespace(sim=m.FastCarbonSim(env.configuration), tracker=SimpleNamespace(known=np.ones(225)),
                              cfg=env.configuration, _action_logp=lambda *args: 0.)
    def dist(i):
        return m.TORUS_MANHATTAN[[p for _,p in sim.bases[i]]].min(axis=0)
    logits = np.zeros((5,15,15))
    def ctx():
        return m._X5(pretend, sim, 1, dist(1), dist(0), logits, logits[:3], logits, lambda value: None, 199)
    state = ctx()
    assert abs(state.cash-18.58)<.01 and abs(state.total-1252.68)<.01
    m._x5_rescue(state)
    assert len(state.raters) == 1
    safe = ctx()
    safe.cash = 500.
    m._x5_rescue(safe)
    assert not safe.raters
    goal = m._x5_target(state)
    assert np.isfinite(goal).all() and len(goal) == 6
    m._x5_grow(state)
    assert len(state.raters) == 1  # Opening stops at step 100.
    m._x5_press(state)
    assert len(state.raters) == 1  # Never raid at the expense of a broken economy.
    return dict(checks='passed', old_seed=g['seed'], seat=1, turn=100, cash=state.cash,
                in_transit=round(state.total, 2), rescue_triggered=True, rich_control_triggered=False,
                input='archived masked observation; zero logits, mechanism check only')


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    v = run(folder)
    arena.locked(folder/'checks.json', v)
    print(v)

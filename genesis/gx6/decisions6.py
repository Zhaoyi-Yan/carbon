"""Offline fixed-work comparison on the X6 player's historical observations."""
from concurrent.futures import ProcessPoolExecutor
import copy
import gzip
from types import SimpleNamespace

from source6 import HERE, BASE, read, save, sha, benchmark
from zerosum_env.envs.carbon import carbon
from pathlib import Path
import sys
import json
import statistics

STEPS = (100, 130, 160, 190, 220)
DATA = HERE / 'evidence'
NAMES = ('K', 'E', 'X6')


def instrument(name, path):
    # In memory only. Disable time-dependent shortcuts. Keep the installed
    # pruning, replies, decoder and scoring; use four plies and a final judge.
    text = path.read_text()

    def edit(old, new):
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    edit('cap=min(rem_moves,14 if rem_moves<=18 else 10)', 'cap=4')
    stage = '        ow_l,ob_l=self._predict(state,pid,known,ow_l,ob_l)'
    edit(stage, stage + '''
        if self.history_only:
            return {}
        self.initial = state
''')
    stage = '        if len(cands) <= 1 or rem_moves <= 0 or'
    edit(stage, '''        self.audit = dict(pool=[a for a,lp in cands], full=[], first=0,
                          short=[], final=0, swapped=0, roll=0)
''' + stage)
    stage = '        best=int(score.argmax());winning=best'
    edit(stage, stage + '''
        self.audit.update(first=best, full=replies)
''')
    stage = '                hv=evaluate(group[::len(rivals)],self.net)'
    edit(stage, '''                self.audit['short'] = list(map(int, active))
                self.audit['roll'] = int(active[int(rank(mat,active,rivals,weights)[0].argmax())])
                othermat = mat.copy()
                alt = evaluate(group[::len(rivals)], self.alt_main)
                othermat[:,0]=.62*alt+.38*mat[:,0]
                self.audit['swapped'] = int(active[int(rank(othermat,active,rivals,weights)[0].argmax())])
''' + stage)
    stage = '            self._ready_depth=depth=turn'
    edit(stage, stage + '''
            self.audit['final'] = int(winning)
''')
    mod = benchmark.load_strategy('probe_'+name, path, source=text.encode())
    mod.time = SimpleNamespace(perf_counter=lambda: 0.)
    return mod


def initialize(paths):
    global models
    spec = read(DATA/'schedule.json')
    expected = [spec['opponents']['Tingchao'], BASE, spec['entries']['X6']['sha256']]
    assert [sha(p) for p in paths] == expected
    models = {n: instrument(n, p) for n, p in zip(NAMES, paths)}


def clone(history, name):
    mod = models[name]
    agent = mod.NeuralSearchAgentV10.__new__(mod.NeuralSearchAgentV10)
    agent.__dict__.update(vars(history))
    for k in ('tracker', '_past', '_belief', 'prev_obs'):
        if hasattr(history, k):
            setattr(agent, k, copy.deepcopy(getattr(history, k)))
    agent.net, agent.rollout_net = mod._NET_MAIN, mod._NET_ROLL
    agent.alt_main = models['E' if name == 'X6' else 'X6']._NET_MAIN
    agent.history_only = False
    agent._x4_cache, agent._x4_hits = {}, 0
    return agent


def sample(game, seat, step, obs, cfg, history, orders):
    actions, diagnostic = {}, {}
    for name in NAMES:
        agent = clone(history, name)
        action = agent.act(obs, cfg)
        d = agent.audit
        assert d['pool'][d['final']] == action
        if len(d['pool']) > 1:
            assert agent.last_stats['d_reached'] == 4 and agent.last_stats['used_heavy_judge']
        actions[name] = action
        diagnostic[name] = d
    e, x, k = [diagnostic[n] for n in ('E','X6','K')]
    assert x['pool'] == e['pool'] and x['full'] == e['full']
    actual = orders[seat]
    foe = orders[1-seat]
    mine = obs['players'][seat]
    theirs = obs['players'][1-seat]
    def roles(which, units, x, y):
        return sum(x.get(i)!=y.get(i) for i,v in units.items() if v[2]==which)
    def changes(a,b):
        return dict(collect=roles('COLLECTOR',mine[2],a,b), plant=roles('PLANTER',mine[2],a,b),
                    base=sum(a.get(i)!=b.get(i) for i in mine[1]))
    def dist(a,b):
        return sum(a.get(i)!=b.get(i) for i in set(a)|set(b))
    def nearest(a, pool):
        return min((dist(a,b) for b in pool), default=None)
    def variants(pool):
        return len({tuple(a.get(i) for i,v in mine[2].items() if v[2]=='PLANTER') for a in pool})
    def coverage(units, official, moves, other, other_moves):
        def dest(uid, unit, order):
            return models['E'].MOVE_TUP[unit[0]][models['E'].STR_TO_DIR[order.get(uid)]]
        occupied = {dest(uid,unit,other_moves) for uid,unit in other.items()}
        result = []
        for uid,unit in units.items():
            contact = dest(uid,unit,official) in occupied
            covered = any(m.get(uid)==official.get(uid) for m in moves)
            result.append([unit[2],contact,covered])
        return result
    return dict(seed=game['seed'],seat=seat,step=step,workers=len(mine[2]),
                planters=sum(v[2]=='PLANTER' for v in mine[2].values()),
                enemy_workers=len(theirs[2]),candidates=len(x['pool']), replies=len(x['full']),
                original_pool=len(k['pool']), same_pool=k['pool']==x['pool'],
                lost_from_original=sum(a not in x['pool'] for a in k['pool']),
                gained_on_original=sum(a not in k['pool'] for a in x['pool']),
                planter_variants=variants(x['pool']),original_planter_variants=variants(k['pool']),
                K_E=changes(actions['K'],actions['E']),E_X6=changes(actions['E'],actions['X6']),
                K_X6=changes(actions['K'],actions['X6']),same_first=x['first']==e['first'],
                same_survivors=set(e['short'])==set(x['short']),E_winner_pruned=e['final'] not in x['short'],
                X6_winner_pruned=x['final'] not in e['short'],shared_pool=x['pool'],
                reply_pool=x['full'],prior_k_removed=actions['K'] not in x['pool'],
                E=e['final'],X6=x['final'],K=actions['K'],E_new_main=e['swapped'],
                X6_old_main=x['swapped'],X6_roll=x['roll'],E_roll=e['roll'],
                enemy_cover=coverage(theirs[2],foe,x['full'],mine[2],actual),
                own_cover=coverage(mine[2],actual,x['pool'],theirs[2],foe),
                logged=actual,opponent=foe,logged_in_pool=actual in x['pool'],
                matches_logged=actual==actions['X6'],nearest_reply=nearest(foe,x['full']))


def replay(game):
    names = [p['name'] for p in game['players']]
    seat = names.index('X6')
    st, env = benchmark.new_game(game['seed'], 300)
    cfg = env.configuration
    mod = models['E']
    mod.NeuralSearchAgentV10.history_only = True
    out = []
    for step,(orders,money) in enumerate(game['actions_and_post_cash']):
        obs = benchmark.observe(st,seat,step)
        if step in STEPS:
            out.append(sample(game,seat,step,obs,cfg,mod._AGENT,orders))
        if step == STEPS[-1]:
            break
        # Update the masked map and opponent model from recorded history only.
        # These are shared by all variants, without replaying past searches.
        mod.agent(obs, cfg)
        for i in range(2):
            st[i].action = orders[i]
        carbon.compute_next_board(st,env)
        assert [a[0] for a in st[0].observation.players] == money
    return out


def summarize(rows):
    def different(key):
        return sum(any(a[key].values()) for a in rows)
    def total(key):
        return sum(a[key] for a in rows)
    def flips(a,b):
        return sum(r[a]!=r[b] for r in rows)
    return dict(n=len(rows),K_E=different('K_E'),E_X6=different('E_X6'),K_X6=different('K_X6'),
                units={k:sum(a['E_X6'][k] for a in rows) for k in ['collect','plant','base']},
                E_new_main=flips('E','E_new_main'),X6_old_main=flips('X6','X6_old_main'),
                E_new_roll=flips('E','X6_old_main'),X6_old_roll=flips('E_new_main','X6'),
                mean_candidates=statistics.mean(a['candidates'] for a in rows),
                mean_replies=statistics.mean(a['replies'] for a in rows),
                changed_set=sum(a['gained_on_original']>0 or a['lost_from_original']>0 for a in rows),
                orig_selected_missing=total('prior_k_removed'),
                no_planter_choice=sum(a['planter_variants']==1 and a['planters']>0 for a in rows),
                with_planter=sum(a['planters']>0 for a in rows),
                first_agree=total('same_first'),
                survivor_agree=total('same_survivors'),E_winner_pruned=total('E_winner_pruned'),
                X6_winner_pruned=total('X6_winner_pruned'),logged_in_pool=total('logged_in_pool'),
                matches_logged=total('matches_logged'),
                exact_reply=sum(a['nearest_reply']==0 for a in rows),
                within_one=sum(a['nearest_reply'] is not None and a['nearest_reply']<=1 for a in rows))


if __name__ == '__main__':
    games = [json.loads(line) for line in gzip.open(DATA/'holdout.jsonl.gz')]
    games = [g for g in games if 'Tingchao' in [p['name'] for p in g['players']]]
    paths = list(map(Path, sys.argv[1:4]))
    if '--smoke' in sys.argv:
        initialize(paths)
        STEPS=(100,)
        print(summarize(replay(games[0])))
    else:
        assert len(games)==20
        with ProcessPoolExecutor(4,initializer=initialize,initargs=(paths,)) as pool:
            groups=list(pool.map(replay,games))
        rows=[r for group in groups for r in group]
        assert len(rows)==100
        save(Path(sys.argv[4]),dict(steps=list(STEPS),summary=summarize(rows),rows=rows))
        print(summarize(rows))

"""Freeze the public replay selection and split by initial board, before training."""
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'carbon-rebuild'))
from scan import metrics

ORBIT = '4205ffed8606a7df111a440a2d2f6f3e'


def dump(filename, data):
    (HERE / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def summarize_game(job,g):
    m = g['metadata']
    assert m['id'] == job['id'] and m['game'] == job['game']
    idx = next(i for i, s in enumerate(m['order']) if m['strategies'][s]['id'] == ORBIT)
    assert len(g['events']) == g['total_events']
    row = metrics(g, ORBIT, idx)
    row['timing'] = m['action_timing'][m['order'][idx]]
    row['trajectory'] = {s[0]:[round(a-b, 2) for a,b in zip(s[idx+1],s[2-idx])]
                         for s in g['samples'] if s[0] in (50,100,150,190,250,299)}
    return row


def own_summary(work):
    games = json.loads((work / 'matches.json').read_text())['matches']
    rows = [summarize_game(g, json.loads((work / (g['id']+'.json')).read_text())) for g in games]
    dump('orbit-online.json', rows)


def layout(obs):
    # Used solely to group maps. Full carbon never enters the agent or training features.
    key = [15, obs['full_carbon'], [sorted(p[1].values()) for p in obs['players']]]
    return hashlib.sha256(json.dumps(key,separators=(',', ':')).encode()).hexdigest()


def trajectory(frames):
    metrics = [Counter(),Counter()]
    for t in range(299):
        old = frames[t][0]['observation']
        new = frames[t+1][0]['observation']
        for i in (0,1):
            row = metrics[i]
            team, post = old['players'][i], new['players'][i]
            row['tree_turns'] += len(team[3])
            row['tree_income'] += sum(new['trees'][tid][1] for tid in post[3] if tid in new['trees'])
            row['cargo_turns'] += sum(w[1] for w in team[2].values())
            for wid, (pos, cargo, kind) in team[2].items():
                if wid not in post[2]:
                    row['dead_cargo'] += cargo
                if kind != 'COLLECTOR' or cargo < 100:
                    continue
                row['heavy_steps'] += 1
                if wid not in post[2]:
                    row['heavy_lost'] += 1
                elif post[2][wid][0] in team[1].values():
                    row['heavy_home'] += 1
            if t+1 in (100,150,250,299):
                row[f'cash{t+1}'] = post[0]
    return metrics


def summarize(records):
    c = sum(records, Counter())
    n = len(records)
    result = {key: round(c[key]/n, 2) for key in
              ('dead_cargo','tree_income','heavy_home','cash100','cash150','cash250','cash299')}
    result.update(seats=n, mean_trees=round(c['tree_turns']/(299*n),2),
                  mean_cargo=round(c['cargo_turns']/(299*n),2),
                  losses_per_1000_heavy_steps=round(1000*c['heavy_lost']/max(1,c['heavy_steps']),2))
    return result


def panel(work):
    board = json.loads((work/'board.json').read_text())
    top = sorted([a for a in board['strategies'] + board['extra']
                  if a['board']=='heavy' and a['board_rank']<=20],key=lambda a:a['board_rank'])
    ranks = {s['id']:s['board_rank'] for s in top}
    assert sorted(ranks.values()) == list(range(1,21))
    groups = defaultdict(list)
    manifest = []
    seen = set()
    for g in json.loads((work/'replays/index.json').read_text()):
        if g['steps'] != 299 or set(g['statuses'].values()) != {'DONE'}:
            continue
        key = (g['id'],g['game'])
        assert key not in seen
        seen.add(key)
        data = (work/'replays'/g['file']).read_bytes()
        replay = json.loads(gzip.decompress(data))
        frames = replay['steps']
        assert len(frames) == 300
        rk = [ranks.get(g['strategies'][s]['id']) for s in g['order']]
        sha = layout(frames[0][0]['observation'])
        manifest.append(dict(id=g['id'], game=g['game'], file=g['file'], ranks=rk, layout=sha,
                             sha256=hashlib.sha256(data).hexdigest()))
        if not any(rk):
            continue
        stats = trajectory(frames)
        for i, rank in enumerate(rk):
            if not rank:
                continue
            groups[rank].append(stats[i])
            if rank != ranks[ORBIT]:
                win = g['scores'][g['order'][i]] > g['scores'][g['order'][1-i]]
                groups['win' if win else 'other'].append(stats[i])
                groups['1-3' if rank <= 3 else '4-20 ex Orbit'].append(stats[i])
    # Bind both historical seats, repeated maps, and all games of this same match ID.
    components = {}
    for row in manifest:
        x, y = row['layout'], row['id']
        both = components.get(x,{x}) | components.get(y,{y})
        for k in both:
            components[k] = both
    orbit = {m['id'] for m in manifest if ranks[ORBIT] in m['ranks']}
    for row in manifest:
        comp = components[row['layout']]
        f = int(min(x for x in comp if len(x)==64)[:8],16) % 8
        row['split'] = 'orbit' if comp & orbit else {0:'valid',1:'test'}.get(f,'train')
    dump('manifest.json',manifest)
    dump('top20.json',[{**{k:s[k] for k in ('id','name','board_rank','wins','games','rating')},
                         **summarize(groups[s['board_rank']])} for s in top])
    summary = {k:summarize(v) for k,v in groups.items() if isinstance(k,str)}
    summary['orbit'] = summarize(groups[ranks[ORBIT]])
    summary['games'] = dict(Counter(m['split'] for m in manifest))
    summary['with_top20'] = dict(Counter(m['split'] for m in manifest if any(m['ranks'])))
    print(summary)
    dump('cohorts.json',summary)


if __name__ == '__main__':
    work = Path(sys.argv[1])
    own_summary(work)
    panel(work)

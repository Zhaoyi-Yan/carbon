"""Exploratory close-score panel. Frozen candidate, selection by pre-intervention cash only."""
from forks9 import (HERE, GEN, START, DEPTH, BASE, benchmark, layout, save, read, sha, Path, sys,
                    archive, init, play, audit, summary, io, csv, gzip, json, np, ProcessPoolExecutor)

SOURCES = ['g9','g7','g6','g5','g4','g51','gx7','g8']


def select(out):
    old = read(out/'manifest.json')+read(GEN/'gx8/evidence/manifest.json')+read(out/'fork-plan.json')['inputs']
    seen = {r['layout'] for r in old}
    seeds = {r['seed'] for r in old}
    selected, hashes = [], {}
    for name in SOURCES:
        path = GEN/name/'evidence'/('holdout.jsonl.gz' if name=='gx7' else 'actions.jsonl.gz')
        hashes[name] = sha(path)
        for j,g in enumerate(archive(path)):
            if g['turns']<=START or g['seed'] in seeds:
                continue
            prefix = g['actions_and_post_cash'][:START]
            a,b = prefix[-1][1]
            if abs(a-b)>200:
                continue
            code = layout(benchmark.new_game(g['seed'],300)[0])
            if code in seen:
                continue
            seen.add(code)
            seeds.add(g['seed'])
            meta = dict(source=name,index=j,seed=g['seed'],layout=code,
                        prefix_players=[p['name'] for p in g['players']])
            selected.append((meta,prefix))
    return selected,hashes


def main(out,parent=None):
    cases,hashes = select(out)
    tag = read(out/'delivery.json')['sha256']
    plan = dict(parent=BASE,candidate=tag,cases=[m for m,_ in cases],sources=hashes,
                code=sha(Path(__file__)),forks=sha(HERE/'forks9.py'),start=START,depth=DEPTH,
                protocol='Exploratory after pilot. First eligible prefix per unseen map with absolute '
                         'margin <=200 at 277. Do not select by result. Same 3 arms as the main panel.')
    path = out/'close.jsonl.gz'
    if parent:
        save(out/'close-plan.json',plan)
        candidate = out/'yan-QQ-X9.py'
        assert sha(candidate)==tag and sha(parent)==BASE
        jobs = [(case,k) for case in cases for k in (-1,0,1)]
        with ProcessPoolExecutor(5,initializer=init,initargs=(parent,candidate)) as pool:
            runs = list(pool.map(play,jobs))
        with gzip.GzipFile(str(path),'wb',mtime=0) as f:
            for r in runs:
                f.write((json.dumps(r,separators=(',',':'))+'\n').encode())
    assert read(out/'close-plan.json')==plan
    runs = list(archive(path))
    assert len(runs)==3*len(cases)
    table,excluded = [],[]
    for j,case in enumerate(cases):
        group = runs[3*j:3*j+3]
        assert [r['candidate_seat'] for r in group]==[-1,0,1]
        values = [audit(case,r) for r in group]
        if any(len(r['steps'])!=299-START for r in group):
            excluded.append(case[0])
            continue
        base,start = values[0]
        assert abs(start)<=200
        for i,(trial,initial) in enumerate(values[1:]):
            assert start==initial
            sign = 1-2*i
            delta = np.round(sign*(trial-base),4)
            table.append(dict(**case[0],seat=i,initial=round(start*sign,2),
                              baseline=round(base[0]*sign,2),trial=round(trial[0]*sign,2),
                              gain=delta[0],bank=delta[1],trees=delta[2],hire=delta[3]))
    save(out/'close-results.json',dict(complete=summary(table),excluded=excluded,archive=sha(path)))
    buf = io.StringIO()
    writer = csv.DictWriter(buf,list(table[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(table)
    if parent:
        (out/'close.csv').write_text(buf.getvalue())
    assert (out/'close.csv').read_text()==buf.getvalue()
    print('Close-score panel complete and verified.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

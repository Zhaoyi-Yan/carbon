"""Replay every turn before scoring. Requires no policy files or model execution."""
from collections import Counter
import csv
import io
import statistics as st
from panel import (OUT, ROOT, ARCHIVE, EXCLUDE, INVENTORY, PANEL, BLIND, NAMES, HASHES, H, DEPTH,
                   read, sha, group, restore, disagreement, benchmark, advance, finger, idgen,
                   copy, gzip, json, itertools, np, sys)


def table(name, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    for r in rows:
        w.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()})
    path = OUT/(name+'.csv')
    if '--write' in sys.argv and not path.exists():
        path.write_text(buf.getvalue())
    assert path.read_text() == buf.getvalue(), name


def verify():
    plan = read(OUT/'plan.json')
    assert plan['versions']==HASHES and plan['archive']==sha(ROOT/ARCHIVE)
    assert plan['inventory']==INVENTORY and plan['depth']==DEPTH and plan['horizon']==H
    assert plan['exclusions']=={f:sha(ROOT/f) for f in EXCLUDE}
    assert plan['screen']==list(PANEL) and plan['holdout']==BLIND
    used = {r['seed'] for f in EXCLUDE for r in read(ROOT/f) if 'seed' in r}
    blocked = {r['group'] for r in read(ROOT/EXCLUDE[1])}
    cases = plan['cases']
    groups = {c['group'] for c in cases}
    assert len(groups)==len(cases)==12 and groups.isdisjoint(blocked)
    with gzip.open(OUT/'branches.jsonl.gz','rt') as f:
        data = [json.loads(r) for r in f]
    expected = set(itertools.product(range(1,13),NAMES,(0,1)))
    paths = {(r['id'],r['name'],r['arm']):r for r in data}
    assert set(paths)==expected and len(data)==len(expected)
    measures, roots = [],[]
    for j,(case,screen) in enumerate(zip(cases,read(OUT/'screen.json'),strict=True),1):
        assert j==case['id']==screen['id']
        scores = []
        for c,r in zip(case['options'],screen['screens'],strict=True):
            assert BLIND not in (c['actor'],c['foe']) and c['seed'] not in used
            assert c['file']==ARCHIVE and group(c['seed'])==case['group']
            assert all(c[k]==case['options'][0][k] for k in ('test','seed','seat','layout'))
            s,_,_,_,_,_ = restore(c)
            p = s[0].observation.players[1-c['seat']]
            assert set(r['replies'])==set(PANEL)
            for a in r['replies'].values():
                benchmark.validate_actions(a,p)
            scores.append(disagreement(p[2],r['replies']))
            assert scores[-1]==r['disagreement']
        picked = max(range(len(scores)),key=scores.__getitem__)
        assert picked==screen['selected']
        assert len(scores) in ((1,) if case['sample']=='random' else (2,3))
        c = case['options'][picked]
        i = c['seat']
        s,e,v,_,mine,ids = restore(c)
        start = finger(s,v)
        base = dict(id=j, sample=case['sample'], seed=c['seed'], seat=i, t=c['t'],
                    task=c['test'], source_own=c['actor'], source_foe=c['foe'])
        initial = [p[0] for p in s[0].observation.players]
        roots.append(dict(**base, disagreement=scores[picked], options=len(scores),
                          distinct=len({json.dumps(a,sort_keys=True) for a in screen['screens'][picked]['replies'].values()})))
        for name,arm in itertools.product(NAMES,(0,1)):
            row = paths[j,name,arm]
            assert row['start']==start and len(row['steps'])==H
            first = row['steps'][0][0]
            assert first[i]==mine[arm] and first[1-i]==paths[j,name,0]['steps'][0][0][1-i]
            if name in PANEL:
                assert first[1-i]==screen['screens'][picked]['replies'][name]
            ss,ee,ledger = copy.deepcopy((s,e,v))
            idgen._id_dict.clear()
            idgen._id_dict.update(ids)
            for t,(commands,cash) in enumerate(row['steps'],1):
                advance(ss,ee,ledger,commands,cash)
                if t not in (6,10,H):
                    continue
                net = [cash[k]-initial[k] for k in (i,1-i)]
                metrics = dict(**base, opponent=name, arm=arm, step=t, own=net[0], other=net[1],
                               gain=net[0]-net[1], margin=cash[i]-cash[1-i])
                for who,k in zip(('own','other'),(i,1-i)):
                    for field in ('bank','hire','tree','deaths'):
                        metrics[who+'_'+field] = ledger[k][field]-v[k][field]
                    assert abs(metrics[who+'_bank'] + metrics[who+'_tree'] -
                               metrics[who+'_hire'] - metrics[who]) < 1e-5
                measures.append(metrics)
    assert Counter((r['seat'],r['task']) for r in roots)=={(i,t):3 for i in (0,1) for t in ('press','convoy')}
    return roots,measures


def decide(roots, measures, horizon):
    gains = {(m['id'],m['opponent'],m['arm']):m['gain'] for m in measures if m['step']==horizon}
    rows = []
    for root in roots:
        j = root['id']
        d = {n:round(gains[j,n,1]-gains[j,n,0],6) for n in NAMES}
        score = (d['Tingchao']+(d['G4']+d['G6'])/2+d['Seaborgium'])/3
        rows.append(dict(**root,step=horizon,**d, panel=score,
                         flip=int(min(d.values())<0<max(d.values())),
                         strong_flip=int(min(d.values())<=-60 and max(d.values())>=60),
                         panel_change=int(score>0), g4_change=int(d['G4']>0),
                         panel_gain=d[BLIND] if score>0 else 0.,
                         g4_gain=d[BLIND] if d['G4']>0 else 0.))
    return rows


def summarize(rows):
    out = []
    for name in ('original','panel',*PANEL):
        picks = [name!='original' and x[name]>0 for x in rows]
        y = [r[BLIND] for r in rows]
        gains = [alt*delta for alt,delta in zip(picks,y)]
        out.append(dict(step=rows[0]['step'],rule=name,changed=sum(picks),
                        better=sum(g==max(0,v) and v!=0 for g,v in zip(gains,y)),
                        ties=y.count(0),mean_gain=st.mean(gains),
                        mean_regret=st.mean(max(0,v)-g for g,v in zip(gains,y))))
    return out


if __name__=='__main__':
    assert __debug__
    roots,measures = verify()
    by_time = [decide(roots,measures,h) for h in (6,10,H)]
    rows = by_time[-1]
    table('ledger',measures)
    table('paired',sum(by_time,[]))
    table('transfer',[x for batch in by_time for x in summarize(batch)])
    print('Verified 2400 joint turns. Deltas for the 20th turn:')
    for r in rows:
        print(r['id'],r['task'],round(r['disagreement'],3),*[round(r[k],1) for k in (*NAMES,'panel')])
    for item in summarize(rows):
        print(item['rule'],item['changed'],item['better'],item['ties'],
              round(item['mean_gain'],2),round(item['mean_regret'],2))
    for sample in ('random','disagreement','all'):
        block = [r for r in rows if sample in ('all',r['sample'])]
        print(sample, len(block), round(st.mean(x['disagreement'] for x in block),3),
              sum(x['flip'] for x in block),sum(x['strong_flip'] for x in block),
              round(st.mean(x['panel_gain']-x['g4_gain'] for x in block),2))
    diff = np.array([x['panel_gain']-x['g4_gain'] for x in rows])
    print('Different picks',sum(x['panel_change']!=x['g4_change'] for x in rows),
          'map bootstrap vs G4',np.percentile(np.random.default_rng(4591).choice(
              diff,(20000,len(diff))).mean(axis=1),[2.5,97.5]))

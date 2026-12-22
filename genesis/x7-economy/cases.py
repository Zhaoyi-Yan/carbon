"""Freeze the comparisons without conditioning on subsequent income or on who won."""
from economy import HERE,GEN,H
from ledger import Book,Counter,records,read,write,sha,Path,json,gzip
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import sys
from panel import save
from replay import inputs

OUT=HERE/'evidence'
LANES=GEN/'x7-lanes/evidence'
CROSS=GEN/'x7-cross/evidence'
FORK={'x7':CROSS/'branches.jsonl.gz',**{f'g{x}':GEN/f'g{x}/evidence/forks.jsonl.gz' for x in (6,9,12)}}
BASE={'g6':['g4/evidence/actions.jsonl.gz','g4/evidence/confirm/actions.jsonl.gz'],
      'g9':['g8/evidence/actions.jsonl.gz'],'g12':['g11/evidence/actions.jsonl.gz']}
LOCK=dict(model=sha(HERE/'economy.py'),lanes=sha(GEN/'x7-lanes/crossing.py'),
    ledger=sha(HERE/'ledger.py'),forks={k:sha(f) for k,f in FORK.items()},
    archive={f:sha(GEN/f) for fs in BASE.values() for f in fs},
    replay_panels=['public','local','check'],stride=10,t0=30,history=7,
    view='side alternates per window, predicts both sides from that single point of view',
    horizons=list(H),primary=5,
    comparison=dict(x7='same 18 primary decisions as rank.py',g6='stored alternative vs original',
                   g9='first distinct alternative vs control, sufficient horizon required',
                   g12='coordinated clearing vs original, as archived'),
    target='actual change in team cash margin. First step observed, then H forecast steps',
    variants=['transport','book','trees','workers','joint','no_fresh'],
    decision='No use in search. Analyze only after fixed batch. No training or new rollouts.')

def game_inputs(folder,check):
    old=read(LANES/'games.json')
    for j,item in enumerate(inputs(folder)):
        meta=old[j]
        assert item['source']==meta['source']
        if item['split']=='public':
            yield meta,folder
        else:
            yield meta,item['game']['actions_and_post_cash']
    for meta in read(LANES/'check_games.json'):
        yield meta,check

def playlog(seed,seq):
    book=Book(seed)
    for a,cash in seq:
        book.append(a,cash)
    return book

def sample(job):
    meta,data=job
    b=playlog(meta['seed'],data) if meta['split']=='local' else Book.public(meta,data)
    assert len(b.frames)==meta['turns']+1
    # One real player's information set per position; both teams are scored.
    rows=[]
    for t in range(30,len(b.frames)-max(H),10):
        i=(meta['game']+t//10)%2
        for v in b.evaluate(t,i):
            rows.append(dict(game=meta['game'],side=i,t=t,**v))
    return rows

def pairs():
    cases=read(CROSS/'plan.json')['cases']
    rows=list(records(FORK['x7']))
    for c in cases:
        branches={r['arm']:[line[:2] for line in r['steps']] for r in rows if r['id']==c['id']}
        action={'convoy':'pair'}.get(c['test'],c['test'])
        game=next(g for j,g in enumerate(records(GEN/c['file'])) if j==c['index'])
        yield entry('x7',c['id'],c['t'],c['seat'],c['test'],game,branches['original'],branches[action],action)
    for group in ('g6','g9','g12'):
        games=[g for name in BASE[group] for g in records(GEN/name)]
        for j,r in enumerate(records(FORK[group]),1):
            if len(r.get('branches',[]))<2:
                continue
            i=r.get('seat',r.get('side'))
            t=r.get('turn',r.get('t'))
            actor=dict(g6='Genesis-G4',g9='Genesis-G8',g12='G6')[group]
            game,=[g for g in games if g['seed']==r['seed'] and g['players'][i]['name']==actor]
            assert game['layout_sha256']==r['layout']
            if group=='g12':
                bx,by=r['branches']['original'],r['branches']['clear']
                mode='clear'
            else:
                bx,by=[arm['steps'] for arm in r['branches'][:2]]
                if group=='g9':
                    assert r['indices']['G6']==0
                    mode=next(k for k,v in r['indices'].items() if v==1)
                else:
                    mode='alternate'
            if min(len(bx),len(by))<min(H)+1:
                continue
            yield entry(group,j,t,i,r.get('style','transport'),game,bx,by,mode)

def entry(group,num,t,i,style,g,base,alt,action):
    assert base[0][0][1-i]==alt[0][0][1-i]
    assert base[0][0][i]!=alt[0][0][i]
    return (dict(panel=group,case=num,t=t,side=i,mode=action,style=style,seed=g['seed'],
                 players=[p['name'] for p in g['players']],versions=[p['sha256'] for p in g['players']]),
            g['actions_and_post_cash'][:t],base[:11],alt[:11])

def inspect(job):
    meta,prefix,base,alt=job
    i,t=meta['side'],meta['t']
    out=[]
    start=None
    for arm in (base,alt):
        b=playlog(meta['seed'],prefix+arm)
        fingerprint=(b.frames[t],b.paid[t],b.maps[t][i])
        if start is None:
            start=fingerprint
        assert start==fingerprint
        point=[]
        for k in (i,1-i):
            point.append(dict(net=b.diff(t,1,k,'net'),bank=b.diff(t,1,k,'bank'),tree=b.tree(t,1,k),
                              hire=b.diff(t,1,k,'hire')))
        out.append(dict(now=point,results=b.evaluate(t+1,i)))
    return dict(**meta,base=out[0],alt=out[1])

def compact(r):
    if isinstance(r,float):
        return round(r,6)
    if isinstance(r,list):
        return [compact(q) for q in r]
    if isinstance(r,dict):
        return {k:compact(v) for k,v in r.items()}
    return r

if __name__=='__main__':
    games=list(game_inputs(*map(Path,sys.argv[1:])))
    jobs=list(pairs())
    assert len(games)==707 and len(jobs)==214
    write(OUT/'design.json',LOCK)
    with ProcessPoolExecutor(5) as pool:
        tasks=[pool.submit(inspect,job) for job in jobs]
        data=list(pool.map(sample,games,chunksize=3))
        rows=[f.result() for f in tasks]
    write(OUT/'sources.json',[g for g,data in games])
    save(OUT/'estimates.jsonl.gz',[compact(r) for r in chain.from_iterable(data)])
    save(OUT/'pairs.jsonl.gz',list(map(compact,rows)))
    print('Finished',len(data),'archived games and',len(rows),'paired roots')

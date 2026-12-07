"""Read immutable public league snapshots, deduplicate games and select expert seats."""
import argparse, collections, concurrent.futures, gzip, hashlib, json, shutil, subprocess
from pathlib import Path

here=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('cache',type=Path)
p.add_argument('ranking',type=Path)
p.add_argument('snapshots',nargs='+')
p.add_argument('--existing',type=Path)
p.add_argument('--git-cache',type=Path)
args=p.parse_args()
cache=args.cache
(cache/'replays').mkdir(parents=True,exist_ok=True)
board=json.loads(args.ranking.read_text())
ranks=sorted([r for group in board.values() if isinstance(group,list) for r in group
              if r.get('board')=='heavy' and r.get('board_rank')],key=lambda r:r['board_rank'])[:5]
experts={r['id']:r['name'] for r in ranks}
def dl(url,path):
    if path.exists():return
    tmp=path.with_suffix(path.suffix+'.part')
    subprocess.run(['curl','-fsSL','--retry','3','--retry-all-errors','--connect-timeout','6','--retry-delay','1','--max-time','22',url,'-o',str(tmp)],check=True,
                   stdout=subprocess.DEVNULL)
    tmp.replace(path)
def git(*args_):
    return subprocess.check_output(['git','-C',str(args.git_cache),*args_])
if args.git_cache:
    git('fetch','-q','--depth=1','--filter=blob:none','origin',*args.snapshots)
def documents(rev):
    result=[]
    for name in ('index','leaderboard'):
        f=cache/f'{rev}-{name}.json'
        if args.git_cache and not f.exists():
            f.write_bytes(git('show',f'{rev}:{name}.json'))
        elif not f.exists():
            dl(f'https://raw.githubusercontent.com/JUZI1/carbon-league-replays/{rev}/{name}.json',f)
        result.append(json.loads(f.read_text()))
    return rev,*result
with concurrent.futures.ThreadPoolExecutor(1 if args.git_cache else 5) as pool:
    docs=list(pool.map(documents,args.snapshots))
ours=set()
for _,_,leader in docs:
    for group in leader.values():
        if isinstance(group,list):
            ours.update(r['id'] for r in group if r.get('author','').casefold()=='yanzhaoyi')
games={}
for rev,rows,_ in docs:
    for r in rows:
        seats=[r['strategies'][s] for s in r['order']]
        if not any(s['id'] in experts for s in seats) or set(r['statuses'].values())!={'DONE'} or r['steps']!=299:continue
        if any(s['id'] in ours or s['name'].strip().casefold().startswith(('yan-','yan_','yanqq','yan-qq')) for s in seats):continue
        key=(r['id'],r['game'])
        games.setdefault(key,dict(id=r['id'],game=r['game'],file=r['file'],snapshot=rev,seats=seats,
                                  scores=[r['scores'][s] for s in r['order']],created=r['created']))
# Choose a deterministic, bounded sample per expert. Each selected game appears once.
chosen=set()
for eid in experts:
    pool=[k for k,r in games.items() if any(s['id']==eid for s in r['seats'])]
    chosen.update(sorted(pool,key=lambda k:hashlib.sha256(str(k).encode()).digest())[:70])
rows=[games[k] for k in sorted(chosen)]
if args.git_cache:
    for rev in args.snapshots:
        pending=[r['file'] for r in rows if r['snapshot']==rev and not (cache/r['file']).exists() and
                 not (args.existing and (args.existing/r['file']).exists())]
        if pending:
            paths=cache/'restore-paths'
            paths.write_text('\n'.join(pending)+'\n')
            git('restore','--source='+rev,'--worktree','--pathspec-from-file='+str(paths))
            for f in pending:shutil.copyfile(args.git_cache/f, cache/f)
def obtain(r):
    target=cache/r['file']
    prior=args.existing/r['file'] if args.existing else None
    if not target.exists() and prior and prior.exists():shutil.copyfile(prior,target)
    if not target.exists():dl(f"https://raw.githubusercontent.com/JUZI1/carbon-league-replays/{r['snapshot']}/{r['file']}",target)
    raw=target.read_bytes()
    if not raw.startswith(b'\x1f\x8b'):raise ValueError(r['file'])
    r['sha256']=hashlib.sha256(raw).hexdigest()
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    futures={pool.submit(obtain,r):r for r in rows}
    omitted=[]
    for future,r in futures.items():
        try:future.result()
        except (subprocess.CalledProcessError,OSError,ValueError) as e:
            omitted.append(r['file'])
rows=[r for r in rows if 'sha256' in r]
if any(sum(any(s['id']==eid for s in r['seats']) for r in rows)<6 for eid in experts):
    raise RuntimeError('Insufficient examples for one or more experts')
(here/'sources.json').write_text(json.dumps({'snapshots':args.snapshots,'teachers':[{k:r[k] for k in ('id','name','board_rank','rating')} for r in ranks],
              'unavailable_files':omitted,'games':rows},ensure_ascii=False,indent=1)+'\n')
print(len(rows),{name:sum(any(s['id']==eid for s in r['seats']) for r in rows) for eid,name in experts.items()})

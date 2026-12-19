"""Paired opening, tree-control and delivery statistics in top-10 training games."""
import gzip
from collections import Counter,defaultdict
from statistics import mean,median
from common6 import *
from official import layout

DIRS={'':(0,0),'UP':(-1,0),'RIGHT':(0,1),'DOWN':(1,0),'LEFT':(0,-1)}


def distance(p,q):
    a,b=abs(p//15-q//15),abs(p%15-q%15)
    return min(a,15-a)+min(b,15-b)


def move(p,a):
    dy,dx=DIRS[a]
    return (p//15+dy)%15*15+(p%15+dx)%15


def trace(frames):
    total=[Counter(),Counter()]
    for t in range(299):
        old=frames[t][0]['observation']['players']
        new=frames[t+1][0]['observation']['players']
        for s in (0,1):
            r=total[s]
            acts=frames[t+1][s]['action'] or {}
            _,homes,workers,trees=old[s]
            after=new[s]
            r['tree_turns']+=len(trees)
            for uid in after[3]:
                if uid not in trees:
                    r['seize' if uid in old[1-s][3] else 'plant']+=1
            funds=old[s][0]
            count=len(workers)
            for home in homes:
                if home in acts and count<10 and funds>=30:
                    r['hires']+=1
                    count+=1
                    funds-=30
            enemy=[q for q,c,k in old[1-s][2].values() if k=='COLLECTOR']
            for uid,(p,c,kind) in workers.items():
                a=acts.get(uid,'')
                q=move(p,a)
                if kind!='COLLECTOR':
                    r['planter_steps']+=1
                    if uid not in after[2]:
                        r['dead_planters']+=1
                    continue
                if uid not in after[2]:
                    r['lost']+=c
                if c>0 and q in homes.values():
                    r['bank']+=c
                    r['deliveries']+=1
                    if t>=250:
                        r['last49']+=c
                if c<1:
                    r['empty_steps']+=1
                    if a and any(q==cell for cell,weight,job in old[1-s][2].values()
                                  if weight>25 or job=='PLANTER'):
                        r['attack']+=1
                if c>=70:
                    r['heavy']+=1
                    before=min(distance(p,h) for h in homes.values())
                    post=min(distance(q,h) for h in homes.values())
                    r['back']+=post<before
                    r['hold']+=not a
                    r['unsafe']+=any(distance(q,k)<=1 for k in enemy)
            if t+1 in (25,50,100,250,299):
                time=str(t+1)
                r['cash'+time]=after[0]
                r['bank'+time]=r['bank']
                r['forest'+time]=len(after[3])
                r['tree_net'+time]=after[0]-80-r['bank']+30*r['hires']
                r['workers'+time]=len(after[2])
                r['plant'+time]=r['plant']
                r['seize'+time]=r['seize']
    for row in total:
        for name,num,den in (('back_pct','back','heavy'),('unsafe_pct','unsafe','heavy'),
                             ('hold_pct','hold','heavy'),('attack_pct','attack','empty_steps')):
            row[name]=100*row[num]/max(1,row[den])
        row['load']=row['bank']/max(1,row['deliveries'])
        row['avg_trees']=row['tree_turns']/299
    return total


def describe(pairs):
    result={'n':len(pairs),'wins':sum(a['cash299']>b['cash299'] for a,b in pairs)}
    for field in ('cash25','cash50','cash100','cash250','cash299','bank50','bank100','bank250','bank299','bank','last49',
                  'tree_net50','tree_net100','tree_net250','tree_net299','forest50','workers50','avg_trees','plant50',
                  'seize50','plant','seize','lost','dead_planters','back_pct','hold_pct',
                  'unsafe_pct','deliveries','load','attack_pct','hires'):
        diff=[a[field]-b[field] for a,b in pairs]
        result[field]=dict(own=round(mean(a[field] for a,b in pairs),3),
                  delta=round(mean(diff),3),median=round(median(diff),3),positive=sum(x>0 for x in diff))
    return result


def study(out,oldpool,pool,all_games=False):
    ranks={a['id']:a['rank'] for a in json.loads((out/'panel.json').read_text())['panel']}
    seen=set()
    layouts=set()
    seats=defaultdict(list)
    external=[]
    rows=[]
    for base,manifest in ((oldpool,ROOT/'experiments/orbit-v2/manifest.json'),(pool,out/'manifest.json')):
        index={g['file']:g for g in json.loads((base/'index.json').read_bytes())}
        entries=json.loads(manifest.read_bytes())
        if all_games and base==pool:
            # After candidate freeze only. Include top-ten games with our
            # account and evaluation splits. Deduplicate by the replay file.
            entries=[dict(file=g['file']) for g in index.values() if g['steps']==299
                     and set(g['statuses'].values())=={'DONE'} and g['file'] not in seen]
        for item in entries:
            if not all_games and item['split']!='train':
                continue
            g=index[item['file']]
            rank=[ranks.get(g['strategies'][s]['id'],99) for s in g['order']]
            if min(rank)>10:
                continue
            f=base/g['file']
            if 'sha256' in item:
                assert digest(f)==item['sha256']
            assert item['file'] not in seen
            seen.add(item['file'])
            frames=json.loads(gzip.decompress(f.read_bytes()))['steps']
            sha=layout(frames[0][0]['observation'])
            if 'layout' in item:
                assert sha==item['layout']
            layouts.add(sha)
            r=trace(frames)
            rows.append(dict(file=item['file'],layout=sha,sha256=digest(f),ranks=rank,metrics=r))
            for j,a in enumerate(rank):
                if a<=10:
                    pair=(r[j],r[1-j])
                    seats[a].append(pair)
                    if rank[1-j]>10:
                        external.append(pair)
    by_rank={k:describe(v) for k,v in sorted(seats.items())}
    assert len(by_rank)==10
    aggregate=describe(external)
    report=dict(games=len(seen),layouts=len(layouts),seats=sum(map(len,seats.values())),individual=by_rank,outside=aggregate)
    prefix='full-' if all_games else ''
    if all_games:
        for key,test in [('no_first',lambda a,b:1<a<11 and b>10),
                         ('head_to_head',lambda a,b:a==1 and b<=10),
                         ('g4',lambda a,b:a<=10 and b==11)]:
            group=[(row['metrics'][s],row['metrics'][1-s]) for row in rows
                   for s in (0,1) if test(row['ranks'][s],row['ranks'][1-s])]
            if group:
                report[key]=describe(group)
    write(out/(prefix+'leaders.json'),report)
    from branches import save
    save(rows,out/(prefix+'leader-games.jsonl.gz'))
    print(len(rows),report['seats'],aggregate['n'],aggregate['wins'])
    for k,r in by_rank.items():
        print(k,r['n'],r['wins'],*[round(r[key]['delta'],1) for key in (
            'cash50','tree_net299','bank','last49','lost','deliveries','load','back_pct','seize')])
    for k,m in aggregate.items():
        if k not in ('n','wins'):
            print(k,m['own'],m['delta'],m['median'],sum(r[k]['delta']>0 for r in by_rank.values()))


if __name__=='__main__':
    study(*map(Path,sys.argv[1:4]),all_games='--all' in sys.argv)

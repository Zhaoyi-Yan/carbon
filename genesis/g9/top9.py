"""Read-only accounting of public replays and completed G9 logs. No policy or simulator."""
from pathlib import Path
from collections import defaultdict
from statistics import mean,median
import gzip,json,sys
sys.path.insert(1,str(Path(__file__).resolve().parents[1]/'g6/online'))
from study import account,read,save,digest,period,ME,PRE

SNAPSHOTS=['e7f5e554b1ca0ace0954a994b9273c880fc628db','af7d7215f8b19f04fe08521ec6595987fd038787',
           '14bc695f8f08d369a859085eb37789bd9c0c5015']
STAGES=((0,100),(100,225),(225,299),(0,299))
KEYS='delta bank trips hiring net gross ground siphon plant seize plant_spend seize_spend trees planters collectors captured dead_p back_rate hold_rate'.split()


def turnover(frames,events,side):
    # A strict subset of receipts with no dependence on that worker's own
    # starting inventory. Some can still include captured/transferred carbon.
    stock=frames[225][0]['observation']['players'][side][2]
    pending={w for w,(q,b,k) in stock.items() if k=='COLLECTOR' and b>0}
    carried=new=0.
    trips=0
    for a in events:
        if a['t']<=225 or a['kind']!='bank':
            continue
        if a['worker'] in pending:
            carried+=a['load']
            pending.remove(a['worker'])
        else:
            new+=a['load']
            trips+=1
    return dict(first_load=carried,fresh_load=new,fresh_trips=trips)


def compact(path,g,ids,idx):
    obj=json.loads(gzip.decompress(path.read_bytes()))
    frames=obj['steps']
    assert len(frames)==300
    series,events,shared=account(frames,obj['configuration'])
    for side,slot in enumerate(g['order']):
        assert abs(series[side][-1]['cash']-g['scores'][slot])<.02
    row=dict(match=g['id'],game=g['game'],seed=obj['configuration']['randomSeed'],ids=ids,
             source=idx,file=g['file'],sha256=digest(path),finished=g['finished'],
             names=[g['strategies'][i]['name'] for i in g['order']],
             residual=max(abs(x['other']) for seq in series for x in seq[1:]))
    row['stages']={}
    for lo,hi in STAGES:
        summary=[]
        for side,seq in enumerate(series):
            a=period(seq,lo,hi)
            z={k:a[k] for k in KEYS+['cash','cargo','tree_time','heavy','back','hold']}
            z['joint']=sum(lo<t['step']<=hi for t in shared[side])
            z['dead80']=sum(e['kind']=='lost' and e['load']>=80 and lo<e['t']<=hi and
                    e['dest'] not in frames[0][0]['observation']['players'][side][1].values() for e in events[side])
            if lo==225:
                z.update(turnover(frames,events[side],side))
                assert abs(z['first_load']+z['fresh_load']-z['bank'])<.1
            summary.append(z)
        row['stages'][f'{lo}-{hi}']=summary
    return row


def pull(folder,board,paths):
    top=sorted([p for p in read(board)['strategies'] if p['board']=='heavy' and (p['board_rank']<=10 or p['id']==ME)],
               key=lambda p:p['board_rank'])
    assert len(top)==11 and top[10]['id']==ME and top[8]['id']==PRE
    used={r['id'] for r in top}
    rows=[];seen=set()
    for idx,p in enumerate(paths):
        for g in read(p/'index.json'):
            key=(g['id'],g['game'])
            if key in seen or g['steps']!=299 or set(g['statuses'].values())!={'DONE'}:
                continue
            ids=[g['strategies'][slot]['id'] for slot in g['order']]
            if not used.intersection(ids):
                continue
            seen.add(key)
            rows.append(compact(p/g['file'],g,ids,idx))
    meta=dict(observed='2026-12-20 11:01 +08',url='https://117.72.210.134/api/leaderboard',
              ranks=[{k:r[k] for k in ('board_rank','name','id','games','wins','rating','rating_sd','ranking_phase')}
                     for r in top],snapshots=SNAPSHOTS)
    save(folder/'ranks.json',meta)
    raw=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows)
    (folder/'top.jsonl.gz').write_bytes(gzip.compress(raw.encode(),mtime=0))


def diff(row,side,stage,k):
    a,b=row['stages'][stage]
    return (a[k]-b[k])*(1-2*side)


def compare(pairs):
    if not pairs:
        return {'games':0}
    result=dict(games=len(pairs),wins=sum(diff(r,s,'0-299','cash')>0 for r,s in pairs))
    for stage in pairs[0][0]['stages']:
        res={}
        extra=['first_load','fresh_load','fresh_trips'] if stage=='225-299' else []
        for k in KEYS+['joint','dead80','cash','cargo']+extra:
            xs=[diff(r,s,stage,k) for r,s in pairs]
            res[k]=[round(mean(xs),3),round(median(xs),3),sum(x>.001 for x in xs)]
        for k in ('ground','gross','siphon','net'):
            values=[]
            for invert in (0,1):
                sides=[r['stages'][stage][s^invert] for r,s in pairs]
                values.append(round(sum(v[k] for v in sides)/max(1,sum(v['tree_time'] for v in sides)),4))
            res[k+'_per_tree_turn']=values
        result[stage]=res
    return result


def review(folder):
    rows=[json.loads(x) for x in gzip.open(folder/'top.jsonl.gz')]
    ranking=read(folder/'ranks.json')['ranks']
    rank={r['id']:r['board_rank'] for r in ranking}
    assert len(rows)==len({(r['match'],r['game']) for r in rows})
    groups=defaultdict(list)
    for r in rows:
        a,b=[rank.get(i,999) for i in r['ids']]
        winner=int(diff(r,0,'0-299','cash')<0)
        for s,(us,them) in enumerate(((a,b),(b,a))):
            if us<=11:
                groups[f'player_{us}'].append((r,s))
                if them<=10:
                    groups[f'vs10_{us}'].append((r,s))
                if them<=4:
                    groups[f'vs4_{us}'].append((r,s))
        if max(a,b)<=10:
            assert diff(r,winner,'0-299','cash')>0
            groups['top10_winner'].append((r,winner))
            if r['source']==0:
                groups['latest_winner'].append((r,winner))
            if abs(diff(r,0,'0-299','cash'))<=1500:
                groups['within1500'].append((r,winner))
            if abs(diff(r,0,'100-225','cash'))<=400:
                groups['close225'].append((r,winner))
            if diff(r,winner,'100-225','cash')<0:
                groups['comeback225'].append((r,winner))
            if min(a,b)<=4<max(a,b):
                s=int(a>b)
                groups['top4_vs_rest'].append((r,s))
                if r['source']==0:
                    groups['latest_top4_vs_rest'].append((r,s))
                if min(a,b)!=1:
                    groups['omit_leader'].append((r,s))
                groups['elite_'+str(min(a,b))].append((r,s))
    return dict(n=len(rows),worst_residual=max(r['residual'] for r in rows),
                groups={k:compare(v) for k,v in sorted(groups.items())})


def home(folder):
    # Only existing final accounting is used. Do not call a simulator.
    data=read(folder/'results.json')
    rows=data['rows']
    assert len(rows)==40 and all(r['counted'] for r in rows)
    losses={p[0] for p in data['pairs'] if max(p[1:])<0}
    samples={'all':rows,'losses':[r for r in rows if r['margin']<0],
             'both_lost':[r for r in rows if r['seed'] in losses]}
    samples.update({str(s):[r for r in rows if r['seat']==s] for s in (0,1)})
    out={}
    for k,group in samples.items():
        z=[r['checkpoints']['299'] for r in group]
        out[k]=dict(n=len(z),tree_deficit=sum(s['trees_net']<0 for s in z),
            means={j:round(mean(s[j] for s in z),3) for j in z[0]})
    return out


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--verify' not in sys.argv:
        assert len(sys.argv)==6
        pull(folder,Path(sys.argv[2]),list(map(Path,sys.argv[3:])))
    summary=review(folder)
    summary['local']=home(folder)
    if '--verify' in sys.argv:
        assert read(folder/'study.json')==summary
    else:
        save(folder/'study.json',summary)
    print(summary['n'],summary['worst_residual'])

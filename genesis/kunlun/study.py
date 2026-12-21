"""Cash ledger from the official compact summaries. Positive means Tingchao ahead."""
import gzip,json,sys
from pathlib import Path
from statistics import mean,median
from collections import Counter
ID='fde5a58cea402f9ee9c88787fb179f42'
WINDOWS=[(0,50),(50,100),(0,100),(100,220),(220,250),(250,299),(220,299),(0,299)]

def read(f):return json.loads(f.read_bytes())

def game(a):
    m=a['metadata']
    assert a['complete'] and a['next_events_offset'] is None
    order=m['order']
    s=next(i for i,k in enumerate(order) if m['strategies'][k]['id']==ID)
    other=1-s
    name=m['strategies'][order[other]]['name']
    side=lambda i:1 if i==s else -1
    samples={t:[x,y] for t,x,y,_ in a['samples']}
    events=a['events']
    last=m['steps']
    turn1=sorted(e[3] for e in events if e[0]==1 and e[1]=='recruit' and e[2]==s)
    row=dict(id=m['id'],game=m['game'],seat=s,opp=name,turns=last,win=m['winner']==order[s],opening=turn1,
          first=[min((e[0] for e in events if e[1]=='plant' and e[2]==i),default=300) for i in (s,other)],
          time=[round(m['action_timing'][order[i]]['total_seconds']/last,4) for i in (s,other)])
    if last!=299:return row
    assert all(m['scores'][k]==samples[299][i][0] for i,k in enumerate(order))
    def margin(t):return samples[t][s][0]-samples[t][other][0]
    row['cash']={str(t):round(margin(t),2) for t in samples}
    row['cargo']={str(t):round(x[s][4]-x[other][4],3) for t,x in samples.items()}
    row['opp_opening']=sorted(e[3] for e in events if e[0]==1 and e[1]=='recruit' and e[2]==other)
    row['stages']={}
    for start,end in WINDOWS:
        stat=Counter()
        for e in events:
            if not start<e[0]<=end:continue
            j=side(e[2])
            if e[1]=='deposit':
                stat['bank']+=side(e[5])*e[3]
                stat['loads']+=side(e[5])
            if e[1]=='recruit':stat['spend']+=30*j
            if e[1] in ('plant','seize'):stat[e[1]]+=j
            if e[1]=='death' and e[3]=='collector' and e[4] is not None:
                stat['dead_cargo']+=e[4]*j
                stat['heavy_lost']+=int(e[4]>=100)*j
        stat['margin']=margin(end)-margin(start)
        stat['tree_net']=stat['margin']-stat['bank']+stat['spend']
        stat['bank_and_cargo_change']=stat['bank']+row['cargo'][str(end)]-row['cargo'][str(start)]
        for key,ix in (('trees',3),('collectors',1),('planters',2),('in_transit',4)):
            stat[key]=mean(l[s][ix]-l[other][ix] for t,l in samples.items() if start<t<=end)
        row['stages'][f'{start}-{end}']={k:round(stat[k],3) for k in ('margin','bank','loads','spend','bank_and_cargo_change',
             'tree_net','plant','seize','trees','collectors','planters','in_transit','dead_cargo','heavy_lost')}
    return row


def group(rows):
    assert rows
    return dict(n=len(rows),wins=sum(x['win'] for x in rows),
        first=[median([x['first'][j] for x in rows]) for j in (0,1)],
        comeback100=sum(r['cash']['100']<0 and r['win'] for r in rows),
        behind100=sum(r['cash']['100']<0 for r in rows),
        cargo100=round(mean(r['cargo']['100'] for r in rows),3),
        cargo220=round(mean(r['cargo']['220'] for r in rows),3),
        positive_mid_bank=sum(r['stages']['100-220']['bank']>0 for r in rows),
        median_mid_bank=median(r['stages']['100-220']['bank'] for r in rows),
        lead={k:sum(x['cash'][k]>0 for x in rows) for k in ['50','100','150','200','220','250','299']},
        stages={w:{k:round(mean(x['stages'][w][k] for x in rows),3) for k in data}
                for w,data in rows[0]['stages'].items()})


def build(records):
    rows=[game(a) for a in records]
    assert len({(r['id'],r['game']) for r in rows})==len(rows)==41 and sum(r['win'] for r in rows)==36
    full=[r for r in rows if r['turns']==299]
    direct=[r for r in full if r['opp'] in ('yan-QQ-G4','yan-QQ-G6','yan-QQ-G12')]
    assert len(direct)==5
    return dict(all_full=group(full),genesis=group(direct),others=group([r for r in full if not r['opp'].startswith('yan-QQ')]),
        openings=Counter('+'.join(r['opening']) for r in rows),games=rows)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    path=folder/'official.jsonl.gz'
    if '--verify' not in sys.argv:
        games=read(folder/'games.json')
        assert games['next_offset'] is None
        data=[read(folder/'summary'/(a['id']+'.json')) for a in games['matches']]
        path.write_bytes(gzip.compress(b''.join((json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n').encode() for d in data),mtime=0))
    rows=[json.loads(line) for line in gzip.open(path)]
    stats=build(rows)
    if '--verify' in sys.argv:assert stats==read(folder/'study.json')
    else:(folder/'study.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False)+'\n')
    print(stats['openings'])
    for k in ('all_full','genesis','others'):
        g=stats[k]
        print(k,g['n'],g['wins'],g['first'],g['lead'])
        for t in ('0-100','100-220','220-299','0-299'):
            print(t,[round(g['stages'][t][m],1) for m in ('margin','bank','spend','tree_net','plant','seize','trees','loads','dead_cargo')])
    for x in stats['games']:
        if not x['opp'].startswith('yan-QQ'):continue
        print(x['id'][:6],x['opp'],x['first'],[round(x['cash'][t]) for t in ('100','220','250','299')],x['stages']['0-299'])

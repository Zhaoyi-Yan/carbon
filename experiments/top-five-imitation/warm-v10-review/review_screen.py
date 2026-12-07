"""Audit the independently screened specialist with the same referee cash/cargo decomposition."""
import gzip
import json
import statistics
from collections import defaultdict
from ledger import HERE, analyze as ledger
from cargo import analyze as cargo


def main():
    duel=json.loads((HERE/'duels.json').read_text())
    sha=duel['candidate_sha256']
    batches=defaultdict(set)
    for row in duel['screen']['games']:
        if row['accepted']:
            batches[row['batch']].add((row['seed'],row['candidate_seat']))
    rows=[]
    for n,accepted in batches.items():
        with gzip.open(HERE/f'screen-{n}.jsonl.gz') as f:
            for line in f:
                r=json.loads(line)
                seat=[x['sha256'] for x in r['players']].index(sha)
                if (r['seed'],seat) not in accepted:continue
                a=ledger(r,sha)['checkpoints']
                b=cargo(r,sha)['panel']
                tick={t:dict(**a[t],**{k:b[t].get(k,0) for k in ('harvest','positive_harvests','enemy_loot','collector_turns')})
                      for t in sorted(set(a)&set(b))}
                rows.append({'seed':r['seed'],'seat':seat,'turns':tick})
    ticks=sorted(set.intersection(*(set(r['turns']) for r in rows)))
    mean={t:{k:round(statistics.mean(r['turns'][t][k] for r in rows),2)
             for k in rows[0]['turns'][t]} for t in ticks}
    out={'mean':mean,'games':rows}
    (HERE/'screen-economy.json').write_text(json.dumps(out,indent=2)+'\n')
    print(mean[299]);print('per game',[(r['turns'][299]['cash'],r['turns'][299]['harvest'],r['turns'][299]['enemy_loot']) for r in rows])


if __name__=='__main__':
    main()

"""Post-batch descriptive accounting for the exact X9 activation interval."""
from forks9 import Path, sys, archive, audit, read, save, START, np


def main(folder):
    logs = list(archive(folder/'holdout.jsonl.gz'))
    checked = read(folder/'results.json')['holdout']['X8safe']['rows']
    rows = []
    for g,r in zip(logs,checked,strict=True):
        seat = r['seat']
        assert g['seed']==r['seed'] and g['players'][seat]['name']=='X9'
        if g['turns']<=START or not r['full']:
            continue
        meta = dict(seed=g['seed'])
        samples = g['actions_and_post_cash']
        values,initial = audit((meta,samples[:START]),dict(**meta,steps=samples[START:]))
        final,bank,trees,hire = values*(1-2*seat)
        initial *= 1-2*seat
        assert abs(final-r['margin'])<.01 and abs(final-initial-bank-trees-hire)<.01
        rows.append(dict(seed=g['seed'],seat=seat,paired=r['counted'],initial=round(initial,2),
                         final=round(final,2),change=round(final-initial,2),
                         bank=round(bank,4),trees=round(trees,4),hire=round(hire,2)))
    paired = [r for r in rows if r['paired']]
    avg = {key:round(float(np.mean([r[key] for r in paired])),4)
           for key in ('initial','final','change','bank','trees','hire')}
    save(folder/'activation.json',dict(start=START,paired_mean=avg,rows=rows))
    print(avg)


if __name__=='__main__':
    main(Path(sys.argv[1]))

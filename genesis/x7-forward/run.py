"""Frozen batch. Forecast first. Reveal labels only to the accounting stage."""
from source import *
import predict
from predict import forecast, measures


def truth(b, t, i):
    result = measures(b.frames[t:t+7])[[i,1-i]]
    deposits = b.old_receipts(t+6,[5])[5]
    labels = [deposits[j] for j in [i,1-i]]
    for j in (0,1):
        assert deposits[j] <= b.diff(t+6,5,j,'bank') + .00001
    return dict(actual=result.round(6).tolist(),receipts=np.round(labels,6).tolist())


def windows(m):
    for j,base in enumerate((30,115,200)):
        token = int(digest('slot|'+str(m['game'])+'|'+str(j))[:8],16)
        t = base + token%50
        if t+11 <= m['turns']:
            yield t,(j+m['game'])%2


def sample(job):
    m,data = job
    b = open_game(job)
    rows = []
    for t,i in windows(m):
        history = [view(b,j,i) for j in range(t+1)]
        result = forecast(history)
        rows.append(dict(game=m['game'],seed=m['seed'],side=i,t=t,source=m['split'],
                         start=measures(b.frames[t-6:t+1])[[i,1-i]].round(6).tolist(),
                         worlds=result[6][0].round(6).tolist(),**truth(b,t,i)))
    return rows


def paired(job):
    meta,prefix,arms = job
    i,t = meta['side'],meta['t']
    b = playlog(meta['seed'],prefix)
    history = [view(b,j,i) for j in range(t+1)]
    own = [a[0][0][i] for a in arms]
    assert own[0] != own[1] and len(prefix)==t
    snapshots = forecast(history,own)
    results = []
    for n, arm in enumerate(arms):
        # Only now do the opponent orders and later commands enter the bookkeeping.
        actual = playlog(meta['seed'],prefix+arm)
        results.append(dict(choice=own[n], first=snapshots[1][n].round(6).tolist(),
                            worlds=snapshots[6][n].round(6).tolist(), **truth(actual,t,i),
                            final=[actual.frames[t+20][j][0] for j in [i,1-i]]))
    return dict(**meta, arms=results)


def main(k, sparse, check):
    assert sha(Path(k)) == K
    games = inputs([sparse,check])
    jobs = list(rows_for_forks())
    assert len(jobs)==190
    split = allocate(games,jobs)
    write(OUT/'split.json',split)
    write(OUT/'design.json',manifest())
    cohort = [job for m,job in zip(split,games) if m['part']=='train' and list(windows(m))]
    with ProcessPoolExecutor(4,initializer=predict.initialize,initargs=(Path(k),)) as pool:
        short = [pool.submit(paired,j) for j in jobs]
        cases = list(pool.map(sample,cohort))
        pairs_out = [z.result() for z in short]
    save(OUT/'windows.jsonl.gz',[r for batch in cases for r in batch])
    save(OUT/'decisions.jsonl.gz',pairs_out)
    sys.path.insert(0, str(ROOT))  # A legacy experiment also has a score.py
    from score import verify
    verify()


if __name__=='__main__':
    main(*sys.argv[1:])

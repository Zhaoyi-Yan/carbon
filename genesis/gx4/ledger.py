"""Small, human-readable index for all raw logs, including excluded pairs."""
import csv
import io
import json
from pathlib import Path
import sys


def ledger(folder):
    d = json.loads((folder/'results.json').read_bytes())
    title = d['combination']['tested']
    stream = io.StringIO()
    out = csv.writer(stream, lineterminator='\n')
    out.writerow(['phase', 'candidate', 'opponent', 'seed', 'seat', 'counted', 'status', 'turns',
                  'result', 'margin', 'cash', 'opp_cash', 'slow', 'opp_slow', 'margin100', 'margin250',
                  'bank', 'net_tree', 'hire_saving'])
    groups = [(n, v, 'combination' if n == title else 'screen') for n, v in d['screen'].items()]
    groups.append((d['selected'], d['holdout'], 'holdout'))
    for name, table, phase in groups:
        for foe, group in table.items():
            for r in group['rows']:
                seat = r['seat']
                cash = r['cash'] or [None, None]
                cp = r['checkpoints']
                end = cp.get('299', {})
                status = r['status'] if r['status'] != 'completed' or r['full'] else 'early'
                out.writerow([phase, name, foe, r['seed'], seat, int(r['counted']), status, r['turns'],
                              'W' if r['win'] else 'D' if r['draw'] else 'L', r['margin'],
                              cash[seat], cash[1-seat],
                              *[r['players'][seat ^ i]['slow_steps'] for i in (0, 1)],
                              *[cp.get(t, {}).get('margin') for t in ('100', '250')],
                              *[end.get(k) for k in ('bank', 'trees_net', 'hiring')]])
    return stream.getvalue()


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    path = folder/'games.csv'
    text = ledger(folder)
    assert len(text.splitlines()) == 209
    if '--verify' in sys.argv:
        assert path.read_text() == text
    else:
        path.write_text(text)

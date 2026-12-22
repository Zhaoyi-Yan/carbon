"""Offline tables from the completed batch, with no dependencies or web requests."""
from pathlib import Path
import csv
import sys
import json

root=Path(__file__).resolve().parent
def read(name):
    with (root/'evidence'/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
groups=dict(rows=[r for r in read('revision_errors') if r['group']=='pressed'],
            gap=read('revision_gaps'),
            cases=[r for r in read('branch_ranks') if r['group']=='primary'])
text=(root/'view.in').read_text().replace('/*RESULTS*/',json.dumps(groups,separators=(',',':')))
file=root/'results.html'
if '--verify' in sys.argv:
    assert text==file.read_text()
else:
    file.write_text(text)

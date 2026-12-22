"""Render the recorded summary metrics as a single, offline HTML file."""
from pathlib import Path
import csv
import json
import sys
root=Path(__file__).resolve().parent
def load(name):
    with (root/'evidence'/(name+'.csv')).open() as stream:
        return list(csv.DictReader(stream))
data={'accuracy':[r for r in load('accuracy') if r['unit'] in ('base','pressed') and r['method']!='zero'],
      'direction':[r for r in load('direction') if r['method']=='route' and r['threshold']=='30'],
      'events':load('strict'),'mass':load('distribution')}
text=(root/'view.in').read_text().replace('/*DATA*/',json.dumps(data,separators=(',',':')))
out=root/'results.html'
if '--verify' in sys.argv:
    assert out.read_text()==text
else:
    out.write_text(text)

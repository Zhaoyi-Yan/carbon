"""Build an offline comparison table with no external JavaScript or network calls."""
from pathlib import Path
import json
import sys

here=Path(__file__).resolve().parent
out=here/'evidence'
cases=json.loads((out/'plan.json').read_bytes())['cases']
rows=[json.loads(x) for x in (out/'ledgers.jsonl').read_bytes().splitlines()]
for c in cases:
    variants=[r for r in rows if r['id']==c['id']]
    c['scores']={r['arm']:r['totals'] for r in variants}
    c['start']=variants[0]['start']
    c['first']={r['arm']:[[next((j for j in range(1,31) if j not in r['dry_turns'][i]),None),
                          next((x[0] for x in r['deliveries'][i]),None)] for i in range(2)] for r in variants}
text=json.dumps(cases,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
doc=(here/'view.in').read_text().replace('/*ARCHIVE*/',text)
if '--verify' in sys.argv:
    assert (here/'review.html').read_text()==doc
else:
    (here/'review.html').write_text(doc)

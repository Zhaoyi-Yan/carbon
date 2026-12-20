"""Generate a portable, offline explorer of a single public match."""
from study import *


def build(out,pool):
    r=next(r for r in map(json.loads,gzip.open(out/'study.jsonl.gz')) if r['match']==DIRECT)
    f=json.loads(gzip.decompress((pool/r['file']).read_bytes()))['steps']
    assert r['ids']==[DOU,ME]
    compact=[]
    for t,frame in enumerate(f):
        row=[]
        for s in (1,0):
            p=frame[0]['observation']['players'][s]
            stats=r['series'][s][t]
            row.append(dict(c=p[0],b=stats['cargo'],t=[q for q,a in p[3].values()],
                     h=list(p[1].values()),w=[[int(k.split('-')[-1]),q,round(b,4),int(kind=='PLANTER')]
                         for k,(q,b,kind) in p[2].items()],bank=round(stats.get('bank',0),2),
                     net=round(stats.get('net',0),2)))
        compact.append(row)
    template=Path(__file__).with_name('plot.html').read_text()
    (out/'G6-vs-Doushen.html').write_text(template.replace('__MATCH__',json.dumps(compact,separators=(',',':'))))


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))

"""Standalone local comparison of the two X7 games and already computed branches."""
from core import *

def prepare(src):
    board=[]
    for i in (0,1):
        game=next(g for g in records(src/'landmarks.jsonl.gz') if g['seed']==SEED and g['source']['players'][i]=='X7')
        board.append([[[round(p[k],2) for k in ['cash','cargo','bank','tree','workers','trees','life','pressure']]
                       for p in (game['points'][str(t)][i],game['points'][str(t)][1-i])] for t in range(1,125)])
    arms={}
    for file in ('route','forks'):
        for r in read(src/(file+'.json')):
            key=str(r['seat'])+'-'+str(r['depth'])
            pts=r['points']['20']
            u,v=pts['teams']
            arms.setdefault(key,{})[r['arm']]=[round(u['bank'],2),u['dry'],round(pts['margin'],2)]
    return json.dumps([board,arms],separators=(',',':'))

if __name__=='__main__':
    data=prepare(HERE/'evidence')
    html=(HERE/'view.in').read_text().replace('DATA_HERE',data)
    out=HERE/'case.html'
    if '--verify' in sys.argv:
        assert out.read_text()==html
    else:
        out.write_text(html)

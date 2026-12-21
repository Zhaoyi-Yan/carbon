"""Apply selected additions to the exact X4-E single file."""
from learn5 import HERE, digest
from pathlib import Path
import json
import sys
sys.path.insert(1, str(HERE.parent/'gx4'))
from bundle4 import once, inject

BASE = '826c0d82ea3da9c9eec1005b8bf44645606473d03c16dae07c0f566dc83e0aa2'
PARENT = 'bc5322dba3c28642f59a9f59e90714daca85ff7e'
MODS = {'G': 'grow', 'T': 'flow', 'R': 'rescue', 'P': 'press'}


def pack(base, name, dest):
    assert digest(base) == BASE and name and name == ''.join(n for n in MODS if n in name)
    src = base.read_text()
    blocks = [(HERE/'context.py').read_text()]
    setup = ['        x5=_X5(self,state,pid,d_my_b,d_op_b,mw_l,mb_l,ow_l,_add_cand,rem_moves)']
    if 'T' in name or 'G' in name:
        model = json.loads((HERE/'evidence/prototypes.json').read_bytes())
        data = [model[k] for k in ('x', 'y', 'scale', 'conditional')]
        blocks.append(once((HERE/'targets.py').read_text(), '__PROTOTYPES__', repr(data)))
        setup.append('        x5.goal=_x5_target(x5)')
    for flag in name:
        blocks.append((HERE/(MODS[flag]+'.py')).read_text())
        setup.append('        _x5_'+MODS[flag]+'(x5)')
    src = inject(src, 'class NeuralSearchAgentV10:', '\n\n'.join(blocks)+'\n\n')
    src = inject(src, '        _add_cand(_x4_corridor(', '\n'.join(setup)+'\n')
    src = once(src, '        base=np.array(adjust,float)', '        base=np.array(adjust,float)+x5.price(grid,n,prob)')
    src = ('# Genesis-X5-'+name+' on X4-E. Additions: '+', '.join(MODS[k] for k in name)+'.\n'
           '# Opening targets from archived Yig-v2 public summaries (Cthulhu). Inherited credits below.\n'+src)
    buf = src.encode()
    assert len(buf) < 10_000_000
    compile(buf, str(dest), 'exec')
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        assert dest.read_bytes() == buf
    else:
        dest.write_bytes(buf)
    return dict(modules=name, bytes=len(buf), sha256=digest(dest), parent=BASE)


def path(out, name):
    return out/('Genesis-X5-'+name+'.py')


if __name__ == '__main__':
    print(pack(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])))

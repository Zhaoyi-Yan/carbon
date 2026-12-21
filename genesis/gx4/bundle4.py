"""Build byte-exact standalone strategies without redistributing the third-party base."""
from pathlib import Path
import hashlib
import sys

HERE = Path(__file__).resolve().parent
X2 = '81acc7a3066574e29da169a280f5f1bd3a007b56bbb5e52c2b2953107d48b9f8'
K = 'db2c4be3e40dde04917c12cf69742f65f07afacbf472a487d5d2f7594f044eae'
URL = 'https://117.72.210.134/source/fde5a58cea402f9ee9c88787fb179f42'


def once(src, a, b):
    assert src.count(a) == 1, (a, src.count(a))
    return src.replace(a, b)


def inject(src, where, addition):
    return once(src, where, addition + where)


def eastern(src):
    head = ('# Genesis-X4-E, derived from 昆仑听潮 (KunlunCarbon2026), including both networks.\n'
            '# '+URL+'\n'
            '# X4 adds a two-turn escape proposal and reuse of same-view rollout policies.\n')
    src = inject(src, 'class NeuralSearchAgentV10:', (HERE/'e.py').read_text()+'\n\n')
    src = inject(src, '    res = _AGENT.act(obs, cfg)', '    _AGENT._x4_cache = {}\n    _AGENT._x4_hits = 0\n')
    src = inject(src, '    _RUNTIME["last_stats"] = _AGENT.last_stats',
                 "    _AGENT.last_stats['x4_hits'] = _AGENT._x4_hits\n    _AGENT._x4_cache.clear()\n")
    src = inject(src, '        tactical,exposure=self._contact(',
                 '        _add_cand(_x4_corridor(self,state,pid,mw_l,mb_l,ow_l,d_my_b,rem_moves))\n')
    start = src.index('        xs=fast_encode_batch_v10(batch+batch,')
    end = src.index('        for k, i in enumerate(live):', start)
    src = src[:start]+'        mw_r,mb_r=_x4_policies(self,batch,pid)\n'+src[end:]
    src = once(src, '_, _, _, _, wlog_arr, d1_arr, cd_arr, _ = eval_net.forward(',
               'x4_m, _, x4_b, _, wlog_arr, d1_arr, cd_arr, _ = eval_net.forward(')
    src = once(src, 'np.stack(xs, axis=0), need_policy=False, need_value=True, need_carbon=False',
               'np.stack(xs, axis=0), need_policy=eval_net is self.rollout_net, need_value=True, need_carbon=False')
    src = inject(src, '                tev = compute_exact_tree_ev_diff(worlds[idx]',
                 '''                if eval_net is self.rollout_net:
                    w = worlds[idx]
                    self._x4_cache[id(w)] = (w, w.step, pid, x4_m[k], x4_b[k])
''')
    return head + src


def western(src, variant):
    assert variant in ('A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC')
    head = '# Genesis-X4-' + variant + ' on X2, inherited credits below.\n'
    mods = '\n\n'.join((HERE/(x.lower()+'.py')).read_text() for x in variant)
    code = 'def _x4_reduce(values, weights, states, side, cfg):\n'
    if 'C' in variant:
        code += '    values = _x4_assets(states, side, cfg, values)\n'
    if 'A' in variant:
        code += '    values = _x4_recovery(states, side, cfg, values)\n'
    code += '    return ' + ('_x4_matrix' if 'B' in variant else '_g4_combine') + '(values, weights)\n'
    src = inject(src, 'def _g4_refine(', mods + '\n\n' + code + '\n\n')
    extra = ''
    if 'A' in variant:
        extra += '    safe=_x4_reserve(board,side,plans,lp,cfg,left)\n'
        src = inject(src, '    states=[states[j*m+k] for j in keep for k in range(m)]',
                     '    keep=_x4_keep(order,keep,safe)\n')
        src = inject(src, '        slots=[j*m+k for j in indices for k in range(m)]',
                     '''        if safe:
            order=sorted(range(1,len(keep)),key=lambda j:-score[j]-10*lp[keep[j]])
            indices=_x4_keep(order,indices,{j for j,i in enumerate(keep) if i in safe})
''')
    if 'B' in variant:
        extra += '''    replies,weights=_x4_reply(board,side,plans,replies,weights,emv,erc,cfg)
    m=len(replies)
'''
    src = inject(src, '    if len(plans)==1:\n        return anchor', extra)
    old = '_g4_combine(_state_values(states,side,cfg,start),weights)'
    assert src.count(old) == 2
    src = src.replace(old, '_x4_reduce(_state_values(states,side,cfg,start),weights,states,side,cfg)')
    src = once(src, 'score=_g4_combine(values,weights)', 'score=_x4_reduce(values,weights,states,side,cfg)')
    if 'B' in variant:
        src = once(src, 'score=_g4_combine([b.cash[side]', 'score=_x4_matrix([b.cash[side]')
    if 'C' in variant:
        src = once(src, 'def agent(observation,configuration=None):', 'def _x4_agent(observation,configuration=None):')
        src += '''


def agent(observation, configuration=None):
    return _x4_close(observation, configuration or DEFAULT_CFG, _x4_agent(observation, configuration))
'''
    return head + src


def build(base, variant, target):
    raw = base.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (K if variant == 'E' else X2)
    src = eastern(raw.decode()) if variant == 'E' else western(raw.decode(), variant)
    out = src.encode()
    assert len(out) < 10_000_000
    compile(out, str(target), 'exec')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        assert target.read_bytes() == out, target
    else:
        target.write_bytes(out)
    return dict(variant=variant, sha256=hashlib.sha256(out).hexdigest(), bytes=len(out),
                base='Tingchao' if variant == 'E' else 'X2')


if __name__ == '__main__':
    print(build(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])))

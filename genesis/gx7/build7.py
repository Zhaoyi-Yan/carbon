"""Rebuild the X7 file from public Kunlun Tingchao plus our trained residual."""
from features7 import *
import base64


def build(base,folder,path):
    assert sha(base)==K
    fit=read(folder/'fit.json')
    assert fit['passed'] and fit['weights']==sha(folder/'policy.npz')
    src=base.read_text()
    def edit(old,new):
        nonlocal src
        assert src.count(old)==1,old
        src=src.replace(old,new)
    runtime=(HERE/'runtime7.py').read_text()
    raw=base64.b85encode((folder/'policy.npz').read_bytes()).decode()
    init="""import torch as _x7_t
_X7_NEIGHBORS=_x7_t.from_numpy(MOVE_TABLE.astype(np.int64))
_X7_PARAMS=_x7_load('%s')
""" % raw
    edit('class TorchNetV10:',runtime+'\n'+init+'\nclass TorchNetV10:')
    edit('                my_w = my_wt.contiguous().numpy()', '''                if getattr(self,'_use_x7',False):
                    self._x7_views=_x7_delta(xt,h,my_wt)
                my_w = my_wt.contiguous().numpy()''')
    edit('        mw_l, ow_l, mb_l, ob_l, c_aux = self._root_eval_tta(x0)', '''        self.net._use_x7=True
        try:
            mw_l, ow_l, mb_l, ob_l, c_aux = self._root_eval_tta(x0)
            arr=self.net._x7_views
            assert len(arr)==4
            correction=sum(d4_inverse_worker_logits(x,i) for i,x in enumerate(arr))*.25
        finally:
            self.net._use_x7=False
        original=mw_l.copy()
        mw_l=mw_l+correction''')
    edit('        late=1<rem_moves<=50','''        # The old network can still propose a coordinated plan independently.
        legacy,_=decode_joint_action_v10(state,pid,original,mb_l,self.cfg,enforce_ko_guard=True,
                                          neg_ev_plant_margin=self.neg_ev_plant_margin)
        prefer=_x7_preference(state,pid,legacy,correction)
        late=1<rem_moves<=50''')
    target='        tactical,exposure=self._contact('
    edit(target,'''        _add_cand((legacy,self._action_logp(state,pid,legacy,mw_l,mb_l)))
'''+target)
    edit('        base=np.array(adjust,float)','''        base=np.array(adjust,float)
        if rem_moves>3:
            base+=np.array([prefer(a) for a,_ in cands])''')
    notes="""# yan-QQ-X7. Derived from KunlunCarbon2026's public 昆仑听潮, including the simulator and both original networks.
# https://117.72.210.134/source/fde5a58cea402f9ee9c88787fb179f42
# New local root policy and bounded proposal re-ranking trained on Cthulhu's Yig-v2 actions.
# Public replays from JUZI1/carbon-league-replays, dbf8d81f00122193a5460fd4e42788765f8c3c39.
"""
    data=(notes+src).encode()
    assert len(data)<10_000_000
    compile(data,str(path),'exec')
    if path.exists():
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    return dict(sha256=sha(path),bytes=len(data),base=K,weights=fit['weights'],
                builder=sha(Path(__file__)),runtime=sha(HERE/'runtime7.py'))


def verify(base,folder,path):
    # Replay several test roots without actuating either policy. Match GPU
    # features to CPU inference, including direction reversal and group pooling.
    from fit7 import pack,metric
    import torch
    m=benchmark.load_strategy('x7check',path,source=path.read_bytes())
    w=m._NET_MAIN
    cache=folder/'cache'
    with np.load(cache/'examples.npz') as data:
        labels,logits=data['labels'],data['logits']
    f=np.load(cache/'features.npy',mmap_mode='r')
    rows=read(folder/'examples.json')
    test=np.flatnonzero(np.array([r['split']=='test' for r in rows])[labels[:,6]])
    ids,combine=pack(rows,test,labels,logits)
    scores=logits.copy()
    with torch.inference_mode():
        p=m._X7_PARAMS
        for j in range(0,len(test),2048):
            b=test[j:j+2048]
            x=torch.from_numpy(f[b].reshape(len(b),-1)).float()
            z=torch.from_numpy(logits[b])
            x=torch.cat([((x-p['mean'])*p['inv']).clamp(-5,5),(z-z.mean(1,True)).clamp(-6,6)],1)
            for k in ('0','3','5'):
                x=torch.nn.functional.linear(x,p[k+'.weight'],p[k+'.bias'])
                if k!='5':
                    x=torch.nn.functional.silu(x)
            scores[b]+=x.clamp(-4,4).numpy()
    got=metric(combine(scores),labels[ids,2])
    expected=read(folder/'fit.json')['groups']['all']['after']
    assert abs(got['ce']-expected['ce'])<.0001 and abs(got['accuracy']-expected['accuracy'])<.0002
    t,env=benchmark.new_game(12753153,300)
    # A direct e2e forward check with one real observation on all rotations.
    from zerosum_env.envs.carbon import carbon
    for i,a in enumerate(t[0].observation.players):
        t[i].action={q:('RECCOLLECTOR','RECPLANTER')[j] for j,q in enumerate(a[1])}
    carbon.compute_next_board(t,env)
    obs=benchmark.observe(t,0,1)
    cfg=env.configuration
    tracker=m.ExactMapTracker(0,cfg)
    st=m.SimState.from_obs(obs,carbon_override=tracker.update(obs).tolist())
    grid=m.encode_state_v10(st,0,known_mask=tracker.known,cfg=cfg)
    inputs=np.stack([m.d4_forward_grid(grid,k) for k in range(4)])
    w._use_x7=True
    a=w.forward(inputs,need_carbon=True)
    w._use_x7=False
    b=w.forward(inputs,need_carbon=True)
    for v,u in zip(a,b):
        assert np.array_equal(v,u)
    mask=(inputs[:,5]+inputs[:,8])>.5
    assert np.array_equal((abs(w._x7_views).sum(1)>0),mask) and mask.sum()==8
    return dict(cpu=got,gpu=expected,masked_worker_cells=int(mask.sum()),other_outputs_equal=True)


if __name__=='__main__':
    base,folder,path=map(Path,sys.argv[1:4])
    delivery=build(base,folder,path)
    if '--check' in sys.argv:
        save(folder/'checks.json',verify(base,folder,path))
        save(folder/'delivery.json',delivery)
    print(delivery)

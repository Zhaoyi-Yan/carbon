"""Independent data, packaging, inference and action-log verification."""
from common10 import *
from bundle10 import export
from train10 import Ledger,restore,split,tensor,gpu
from zerosum_env.envs.carbon import carbon
from tempfile import TemporaryDirectory
import torch


def verify_logs(folder,paths=None):
    spec=json.loads((folder/'protocol.json').read_bytes())
    manifest=json.loads((folder/'manifest.json').read_bytes())
    assert digest(folder/'manifest.json')==spec['manifest']
    held=set(spec['layouts'])
    assert len(held)==20 and not held.intersection(spec['full_layouts'])
    assert not {r['layout'] for r in manifest}&held
    assert spec['baselines']==HASH and spec['tags']==TAGS
    count=active=turns=policies=0
    for i in range(STAGES):
        log=folder/f'rollouts{i}.jsonl.gz'
        u=json.loads((folder/f'update{i}.json').read_bytes())
        assert digest(log)==u['rollouts'] and u['device'].startswith('mps')
        assert u['source']==digest(folder/f'value{i}.npz') and u['weights']==digest(folder/f'value{i+1}.npz')
        assert u['delta_norm']>0 and u['adv_std']>0
        checked=readlog(log)
        assert sum(len(r['steps']) for r in checked)==u['steps']
        assert sum(r['policy_samples'] for r in checked)==u['samples']
        for job,r in zip(spec['train'][i],checked,strict=True):
            assert all(job[k]==r[k] for k in job)
            if r['index'] is not None:
                ref=manifest[r['index']]
                assert ref['split']=='train' and ref['seed']==r['seed']
            count+=1
            turns+=len(r['steps'])
            policies+=r['policy_samples']
            active+=int(r['full'])
            if paths is None:
                continue
            st,env=benchmark.new_game(r['seed'],300)
            def advance(cmd):
                for j in (0,1):
                    benchmark.validate_actions(cmd[j],st[0].observation.players[j])
                    st[j].action=cmd[j]
                carbon.compute_next_board(st,env)
            if r['index'] is not None:
                path=paths[ref['source']]/ref['file']
                assert digest(path)==ref['sha256']
                frames=json.loads(gzip.decompress(path.read_bytes()))['steps']
                st[0].observation.full_carbon=frames[0][0]['observation']['full_carbon']
                for j in range(r['start']):
                    advance([z['action'] or {} for z in frames[j+1]])
                assert st[0].observation.players==frames[r['start']][0]['observation']['players']
            else:
                assert layout(st[0].observation) in spec['full_layouts']
            for cmd,cash in r['steps']:
                advance(cmd)
                assert [p[0] for p in st[0].observation.players]==cash
            assert len(r['steps'])==r['end']-r['start'] or any(p.status!='ACTIVE' for p in st)
    return dict(episodes=count,full=active,turns=turns,policy_samples=policies)


def test(folder,base,paths):
    data=split(folder)
    use=(data['split']=='test')&(data['t']>=90)&(data['t']<230)
    x=data['x'][use]
    target=data['y'][use]
    torch_device=gpu()
    def metrics(a,scale=SCALE):
        errors=a[:,:4]*scale[:4]-target[:,:4]
        return dict(mae=np.round(np.abs(errors).mean(0).astype(float),3).tolist(),
                    rmse=np.round(np.sqrt((errors**2).mean(0)).astype(float),3).tolist())
    report=dict(test_midgame=len(x),old=metrics(data['old'][use],np.array([260.,450.,650.,1250.],np.float32)),logs=verify_logs(folder,paths))
    net=Ledger().to(torch_device)
    for i in range(STAGES+1):
        restore(net,folder/f'value{i}.npz')
        with torch.no_grad():
            pred=net(tensor(x,torch_device)).cpu().numpy()
        report[f'stage{i}']=metrics(pred)
    with TemporaryDirectory() as d:
        for i in range(STAGES+1):
            cell=Path(d)/f'g10_{i}.py'
            info=export(base,folder,i,cell)
            if i<STAGES:
                assert info['sha256']==json.loads((folder/f'update{i}.json').read_bytes())['behavior']
        assert info==json.loads((folder/'schedule.json').read_bytes())['candidate']
        v=benchmark.load_strategy('g10_verify',cell,source=cell.read_bytes())
        packed_pred=v._forecast(x,v._V2_PARAMS)
        assert packed_pred.shape==(len(x),14)
        assert np.allclose(packed_pred[:,:7],data['old'][use],atol=.0001)
        deployed=packed_pred[:,7:]
        report['max_abs_error']=float(np.abs(deployed-pred).max())
        assert report['max_abs_error']<.001
        assert np.max(abs(v._g10_eval(x[:,::-1],v._G10_NET)+deployed))<.00001
        assert np.isfinite(deployed).all()
        report['packed']=metrics(deployed)
        # Verify both deployment and feature extraction on a real masked state.
        p=next(i for i,r in enumerate(json.loads((folder/'manifest.json').read_bytes())) if r['split']=='test')
        item=json.loads((folder/'manifest.json').read_bytes())[p]
        path=paths[item['source']]/item['file']
        assert digest(path)==item['sha256']
        replay=json.loads(gzip.decompress(path.read_bytes()))
        s=item['seats'][0]
        track=v.BeliefTracker(s,[b for pl in replay['steps'][0][0]['observation']['players'] for b in pl[1].values()])
        for t,frame in enumerate(replay['steps'][:192]):
            obs=dict(player=s,step=t,players=frame[0]['observation']['players'],carbon=frame[s]['observation']['carbon'])
            belief,_=track.update(obs)
        b=v.SimState.from_obs(obs,belief)
        pick=(data['side']==s)&(data['index']==p)&(data['t']==191)
        assert pick.sum()==1 and np.allclose(v._asset_pair(b,replay['configuration']),data['x'][pick][0],atol=.000001)
        report['build']=info
    write(folder/'verified.json',report)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--verify' in sys.argv:
        saved=json.loads((folder/'verified.json').read_bytes())
        assert saved['logs']==verify_logs(folder)
        assert saved['build']==json.loads((folder/'schedule.json').read_bytes())['candidate']
    else:
        test(folder,Path(sys.argv[2]),list(map(Path,sys.argv[3:6])))
    print('Verified G10 training records.')

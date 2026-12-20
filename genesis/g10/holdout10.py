"""Separate predictions on maps outside the public Orbit-V2 manifest."""
from common10 import *
from tempfile import TemporaryDirectory
from bundle10 import export

def run(folder,base):
    with TemporaryDirectory() as d:
        path=Path(d)/'G10.py'
        saved=export(base,folder,STAGES,path)
        assert saved==json.loads((folder/'schedule.json').read_bytes())['candidate']
        v=benchmark.load_strategy('holdout10',path,source=path.read_bytes())
        data=dict(np.load(folder/'data.npz'))
        records=json.loads((folder/'manifest.json').read_bytes())
        old_maps={p['layout'] for p in json.loads((ROOT/'experiments/orbit-v2/manifest.json').read_bytes())}
        ids=[i for i,r in enumerate(records) if r['split']=='test' and r['layout'] not in old_maps]
        test=np.isin(data['index'],ids)&(data['t']>=90)&(data['t']<230)
        x,y=data['x'][test],data['y'][test,:4]
        def metric(pred,units):
            return np.round(np.abs(pred[:,:4]*units-y).mean(0).astype(float),3).tolist()
        report=dict(maps=len(ids),observations=len(y),horizons=[10,30,60,299],
            old=metric(data['old'][test],[260,450,650,1250]),games=ids)
        for i in range(STAGES+1):
            weights=[u.astype('f') for u in dict(np.load(folder/f'value{i}.npz')).values()]
            report[f'stage{i}']=metric(v._g10_eval(x,[weights]),SCALE[:4])
        write(folder/'holdout.json',report)

if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

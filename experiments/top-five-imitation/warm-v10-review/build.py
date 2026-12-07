"""Add an optional head for the search proposer, retaining the full frozen v10 baseline."""
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE='carbon-baseline-yan-qq-v10:experiments/carbon-top5-dec07/yan-v10-field.py'
SHA='11bd5b59d440bc41a201a55ca1b803328665440fd1ff3215d36f505ab78560b5'


def build():
    raw=subprocess.check_output(['git','-C',str(ROOT),'show',BASE])
    assert hashlib.sha256(raw).hexdigest()==SHA
    source=raw.decode()
    with np.load(HERE/'hunter-head.npz') as f:
        weights=f['coefs']
    tag='def _v5_rotated_heads(x, opponent_x, mine, rival):'
    pre=(HERE/'hunter.py').read_text()+'\n_HUNTER_WEIGHTS = np.asarray('+repr(weights.tolist())+',dtype=np.float32)\n\n'
    start='    sides = []\n    for side, player in enumerate((mine, rival)):'
    hidden='            hidden = latent[2*i+side, cells]'
    after="    if most >= 4 and len(cands) < most:\n        teacher = _ST.get('own_search_prior')"
    for text in (tag,start,hidden,after):
        assert source.count(text)==1,text
    source=source.replace(tag,pre+tag)
    source=source.replace(start,"    hunters = _hunter_context(mine,rival)\n"
         "    hunter_heads = {uid:np.zeros(5,dtype=np.float32) for uid,p in hunters}\n"
         "    _ST['hunter_hints'] = hunter_heads\n"+start)
    source=source.replace(hidden,hidden+"\n            if side == 0 and hunters:\n"
         "                for uid,p in hunters:\n"
         "                    score = hidden[p] @ _HUNTER_WEIGHTS[:-1] + _HUNTER_WEIGHTS[-1]\n"
         "                    hunter_heads[uid] += score[actions] * .25")
    source=source.replace(after,"    if most >= 3 and len(cands) < most:\n"
         "        offer = _hunter_offer(obs,act0,fixed or {},_ST.get('hunter_hints'),prev)\n"
         "        if offer is not None:\n"
         "            marker = tuple(sorted(offer.items()))\n"
         "            if marker not in keys:\n"
         "                cands.append(offer); keys.add(marker)\n"+after)
    compile(source,'hunter_candidate.py','exec')
    assert len(source.encode()) < 10_000_000
    (HERE/'submission.py').write_text(source)
    return hashlib.sha256(source.encode()).hexdigest()


if __name__=='__main__':
    print(build())

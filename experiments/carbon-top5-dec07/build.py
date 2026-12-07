"""Assemble the standalone competition file from an immutable online baseline."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
baseline = subprocess.check_output(['git','show','carbon-baseline-yan-qq-v9:yan-v8-own-prior.py'])
assert hashlib.sha256(baseline).hexdigest() == '83bc00ca52ba42ece876830649c9bc488105e763179b62018558f555bb94fa9c'
src = baseline.decode()
parser = argparse.ArgumentParser()
mode=parser.add_mutually_exclusive_group()
mode.add_argument('--planters', action='store_true')
mode.add_argument('--pursuit', action='store_true')
args = parser.parse_args()
prefix, module, weights, hook, filename = (
    ('_GR_', 'grove.py', 'grove-weights.json', '_gr_play(obs, st["prev"], act)', 'yan-v10-grove.py')
    if args.planters else
    ('_CT_', 'tactics.py', 'weights.json', "_ct_tactics(obs, st['prev'], act, lw)", 'yan-v10-contested.py'))
extra = (root/module).read_text()
if args.pursuit:
    extra += '\n' + (root/'pursuit.py').read_text()
    hook = "_ct_pursuit(obs, st['prev'], act, lw)"
    filename = 'yan-v10-pursuit.py' 
for name, value in json.loads((root/weights).read_text()).items():
    extra += f'\n{prefix}{name} = np.asarray({value!r}, dtype=np.float32)\n'
marker = 'def _act(obs, configuration=None, t0=None):'
anchor = "    st['tr'].set_actions(players, act)"
assert src.count(marker) == src.count(anchor) == 1
src = src.replace(marker, extra+'\n'+marker).replace(anchor,
      "    if configuration is not None:\n        act = "+hook+"\n"+anchor)
compile(src, filename, 'exec')
(root/filename).write_text(src)

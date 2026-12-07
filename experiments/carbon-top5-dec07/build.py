"""Assemble the standalone competition file from an immutable online baseline."""
import argparse
import base64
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
mode.add_argument('--field', action='store_true')
mode.add_argument('--scout', action='store_true')
mode.add_argument('--team', action='store_true')
args = parser.parse_args()
prefix, module, weights, hook, filename = (
    ('_GR_', 'grove.py', 'grove-weights.json', '_gr_play(obs, st["prev"], act)', 'yan-v10-grove.py')
    if args.planters else
    ('_CT_', 'tactics.py', 'weights.json', "_ct_tactics(obs, st['prev'], act, lw)", 'yan-v10-contested.py'))
extra = (root/module).read_text()
if args.pursuit or args.field or args.scout or args.team:
    extra += '\n' + (root/'pursuit.py').read_text()
    hook = "_ct_pursuit(obs, st['prev'], act, lw)"
    filename = 'yan-v10-pursuit.py' 
if args.field or args.scout or args.team:
    # Freeze prior deliverables byte-for-byte. Only the new candidate has a
    # different enemy distribution in its immediate and two-turn calculations.
    start = extra.index('    keys, inputs = _ct_rows(players, 1 - side')
    end = extra.index('    enemy = [opp[2][k] for k in keys]', start)
    extra = extra[:start] + (
        '    predictions = _af_predictions(obs, previous)\n'
        '    if not predictions:\n        return act\n'
        '    keys = tuple(predictions)\n    prob = np.stack(list(predictions.values()))\n'
    ) + extra[end:]
    start = extra.index('    enemy_keys, features = _ct_rows')
    end = extra.index('    own_trees =',start)
    extra = extra[:start] + '    predictions = _af_predictions(obs, previous)\n' + extra[end:]
    extra += '\n' + (root/'field.py').read_text()
    for name, value in json.loads((root/'field-weights.json').read_text()).items():
        extra += f'\n_AF_{name} = np.asarray({value!r}, dtype=np.float32)\n'
    hook = "_af_play(obs, st['prev'], act, lw)"
    filename = 'yan-v10-field.py'
if args.scout:
    extra += '\n' + (root/'scout.py').read_text()
    for name, value in json.loads((root/'scout-weights.json').read_text()).items():
        extra += f'\n_SC_{name} = np.asarray({value!r}, dtype=np.float32)\n'
    hook = "_scout_play(obs, st['prev'], act, lw)"
    filename = 'yan-v10-scout.py'
if args.team:
    encoded = base64.b64encode((root/'team-weights.npz').read_bytes()).decode()
    extra += f'\n_TEAM = _Policy({encoded!r})\n' + (root/'team.py').read_text()
    check = '        lw=_selfcredit_adjust(x,lw)'
    assert src.count(check)==1
    src = src.replace(check,check+'\n        lw,lb=_team_root(obs,x,lw,lb)')
    filename = 'yan-v10-team.py'
for name, value in json.loads((root/weights).read_text()).items():
    extra += f'\n{prefix}{name} = np.asarray({value!r}, dtype=np.float32)\n'
marker = 'def _act(obs, configuration=None, t0=None):'
anchor = "    st['tr'].set_actions(players, act)"
assert src.count(marker) == src.count(anchor) == 1
src = src.replace(marker, extra+'\n'+marker).replace(anchor,
      "    if configuration is not None:\n        act = "+hook+"\n"+anchor)
assert len(src.encode()) <= 10_000_000
compile(src, filename, 'exec')
(root/filename).write_text(src)

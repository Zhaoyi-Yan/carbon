"""Local ablation control. Run frozen v3 with its initial hull locked."""

from pathlib import Path
from runpy import run_path

_v3_agent = run_path(str(Path(__file__).resolve().parents[1] / "yan_tank_v3.py"))["agent"]


def agent(observation, configuration):
    if observation["phase"] == "preparation":
        observation = dict(observation, self=dict(observation["self"], canChangeTankType=False))
    return _v3_agent(observation, configuration)

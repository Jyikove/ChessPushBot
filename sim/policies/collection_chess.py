"""Run the shared FlowPolicy with the collection and segmentation setup."""
from pathlib import Path
import sys

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM), str(SIM.parent / "scripts")]
from duelbot.planning.flow_policy import Policy as FlowPolicy


class Policy(FlowPolicy):
    def __init__(self, setup):
        options = dict(setup, solo_collection=True)
        options.setdefault("home_zone_model", str(SIM / "resources/field"))
        super().__init__(options)

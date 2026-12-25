"""Run the diagram strategy with the standard MuJoCo policy interface."""
from pathlib import Path
import sys

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM), str(SIM.parent / "scripts")]

from duelbot.planning.flow_policy import Policy

__all__ = ["Policy"]

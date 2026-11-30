"""Run the diagram strategy with the standard MuJoCo policy interface."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from duelbot.planning.flow_policy import Policy

__all__ = ["Policy"]

"""Experimental heading/vision policy with high-value lock and pre-contact orbits."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from duelbot.planning.orbit_policy import Policy

__all__ = ["Policy"]

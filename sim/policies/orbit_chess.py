"""Experimental heading/vision policy with high-value lock and pre-contact orbits."""
from pathlib import Path
import sys

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

from duelbot.planning.orbit_policy import Policy

__all__ = ["Policy"]

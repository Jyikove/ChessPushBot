"""Compatibility entry point for the MuJoCo strategy worker."""
from pathlib import Path
import sys

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

from duelbot.planning.policy import Policy

__all__ = ["Policy"]

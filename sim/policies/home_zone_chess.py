"""Optional segmentation ablation for the standard diagram policy."""
from math import cos
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from duelbot.perception.home_zone import HomeZoneVision
from duelbot.planning.flow_policy import Policy as FlowPolicy
from duelbot.settings import HOME_HEADING


class Policy(FlowPolicy):
    def __init__(self, setup):
        super().__init__(setup)
        if model := setup.get("home_zone_model"):
            self.vision = HomeZoneVision(setup["camera"], model)
        self.learned = isinstance(self.vision, HomeZoneVision)
        self.excluded = ()
        self.entry_used = False

    def _candidate(self, yaw):
        self.excluded = tuple(d for d in self._home_excluded() if d.forward >= .22)
        return super()._candidate(yaw)

    def _home_excluded(self):
        return self.vision.confirmed if self.learned else super()._home_excluded()

    def _home_alignment(self, lateral):
        lateral = super()._home_alignment(lateral)
        if not self.learned or self.vision.entry is None or not self.home_near:
            return lateral
        forward, center = self.vision.entry
        if not .20 <= forward <= .68 or cos(self.current_yaw-HOME_HEADING) < .94:
            return lateral
        # The existing return-pickup behavior has priority outside the entry.
        self.entry_used = True
        if self.phase == "push_home":
            return self._center_home(center)
        return max(-.085, min(.085, .65*center))

    def act(self, obs):
        self.excluded = ()
        self.entry_used = False
        if self.learned:
            self.vision.heading = obs["yaw_from_start_rad"]
        return super().act(obs)

    def video_overlay(self):
        overlay = super().video_overlay()
        overlay["excluded"] = [disk.pixel for disk in self.excluded]
        overlay["entry_used"] = self.entry_used and not overlay.get("return_pickup")
        if not self.learned and self.stamp is not None and self.team in self.goals:
            # The original color system estimates a near-edge distance and
            # center. Show its visible entrance support for comparison.
            goal = self.goals[self.team]
            col = int(abs(self.vision.floor_x-goal.forward).argmin())
            whole = self.vision.floor_uv[:, col]
            supports = [p for p in whole
                        if p[0] >= 0 and any(
                            cv2.pointPolygonTest(
                                np.asarray(hull, dtype="float32"),
                                tuple(map(float, p)), False) >= 0
                            for hull in overlay.get("goal", []))]
            if len(supports) >= 2:
                overlay["entry_line"] = [supports[0].tolist(), supports[-1].tolist()]
        return overlay

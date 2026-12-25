"""Map desired body motion to signed Pi-order PWM without opening any device."""
import json
import math
import os
from tempfile import NamedTemporaryFile

STOP = (0, 0, 0, 0)
PI_WHEEL_ORDER = ("FL", "RL", "FR", "RR")


class Drive:
    def __init__(self, profile_path, full_scale_m_s, yaw_arm_m, use_trims=True, fast_pwm=None):
        self.profile_path = profile_path
        profile = json.loads(profile_path.read_text())
        self.pwm = profile["pwm"]
        self.fast_pwm = fast_pwm if fast_pwm is not None else self.pwm
        if type(self.fast_pwm) is not int or not self.pwm <= self.fast_pwm <= 100:
            raise ValueError("fast PWM must be between the calibrated PWM and 100")
        self.gains = profile["wheel_gains"]
        trims = self._profile_trims(profile) if fast_pwm is not None else profile["trims"]
        self.trims = trims if use_trims else dict.fromkeys("wasd", (0., 0.))
        self.full_scale_m_s = full_scale_m_s
        self.yaw_arm_m = yaw_arm_m
        if (profile["version"] != 1 or set(profile["confirmed"]) != set("wasd")
                or type(self.pwm) is not int or not 1 <= self.pwm <= 100
                or len(self.gains) != 4
                or any(not math.isfinite(gain) or gain <= 0 for gain in self.gains)
                or set(self.trims) != set("wasd")
                or any(len(pair) != 2 or any(not math.isfinite(v) or abs(v) > .35 for v in pair)
                       for pair in self.trims.values())
                or any(not math.isfinite(v) or v <= 0 for v in (full_scale_m_s, yaw_arm_m))):
            raise ValueError("invalid drive or wheel calibration profile")

    def _profile_trims(self, profile):
        return profile.get("trims_by_pwm", {}).get(str(self.fast_pwm), profile["trims"])

    @staticmethod
    def checked_trims(trims):
        if not isinstance(trims, dict) or set(trims) != set("wasd"):
            raise ValueError("Four direction trims required")
        for pair in trims.values():
            if (not isinstance(pair, list) or len(pair) != 2 or
                    any(type(v) not in (float, int) or not math.isfinite(v) or abs(v) > .35 for v in pair)):
                raise ValueError("Each trim must be between -35% and +35%")
        return {key: pair.copy() for key, pair in trims.items()}

    def save_trims(self, draft, base):
        trims = self.checked_trims(draft)
        profile = json.loads(self.profile_path.read_text())
        if self._profile_trims(profile) != base or self.trims != base:
            raise ValueError("Calibration changed. Reopen the console before saving.")
        profile.setdefault("trims_by_pwm", {})[str(self.fast_pwm)] = trims
        file = NamedTemporaryFile(mode="w", dir=self.profile_path.parent, delete=False)
        path = file.name
        try:
            with file:
                json.dump(profile, file, indent=2)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(path, self.profile_path)
        finally:
            if os.path.exists(path):
                os.unlink(path)
        self.trims = trims

    def _wheel_mix(self, velocity, trims=None):
        vx, vy, wz = velocity
        if not all(math.isfinite(v) for v in velocity):
            raise ValueError("non-finite velocity")
        f = vx / self.full_scale_m_s
        r = -vy / self.full_scale_m_s
        c = -self.yaw_arm_m * wz / self.full_scale_m_s
        # Blend directional trims in proportion to the base translation axes.
        # Select both from the uncorrected axes, including on diagonals.
        trims = self.trims if trims is None else trims
        cross_f, yaw_f = trims["w" if f >= 0 else "s"]
        cross_r, yaw_r = trims["d" if r >= 0 else "a"]
        forward = f + abs(r) * cross_r
        right = r + abs(f) * cross_f
        clockwise = c + abs(f) * yaw_f + abs(r) * yaw_r
        raw = (forward + right + clockwise, forward - right + clockwise,
               forward - right - clockwise, forward + right - clockwise)
        return tuple(v * gain for v, gain in zip(raw, self.gains, strict=True))

    def _peak_pwm(self, demand):
        calibrated = self.pwm * min(1., demand)
        if self.fast_pwm == self.pwm:
            return calibrated
        # Keep fine adjustments proportional. Reach full output at 70% wheel demand.
        blend = min(1., max(0., (demand - .25) / (.70 - .25)))
        return calibrated + blend * (self.fast_pwm - calibrated)

    def command(self, velocity, *, trims=None, spin_percent=100, full_power=False, cruise_percent=None):
        """Input is forward m/s, left m/s, counterclockwise rad/s."""
        wheels = self._wheel_mix(velocity, trims)
        demand = max(map(abs, wheels))
        if not demand:
            return STOP
        # Scale the entire calibrated mix together, including yaw and lateral alignment.
        if cruise_percent is not None:
            if not 0 <= cruise_percent <= 100:
                raise ValueError("invalid cruise percentage")
            peak = self.fast_pwm * cruise_percent / 100.
        else:
            peak = 100 if full_power else self._peak_pwm(demand)
        scale = peak / demand
        forward, left, yaw = velocity
        if yaw and abs(forward) < 1e-9 and abs(left) < 1e-9:
            scale *= spin_percent / 100
        return tuple(round(v * scale) for v in wheels)

    def travel_seconds(self, seconds, forward, left=0.):
        """Estimate a fixed-distance leg's duration using the command gain."""
        demand = max(map(abs, self._wheel_mix((forward, left, 0.))))
        if not demand:
            return seconds
        return seconds * (self.pwm * min(1., demand)) / self._peak_pwm(demand)

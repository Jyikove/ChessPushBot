"""Map a body-frame command to the simulated motor order FL, FR, RL, RR."""
from dataclasses import dataclass

import numpy as np

from core import WHEEL, wrap


@dataclass(frozen=True)
class HeadingDrive:
    """One visual decision. Only yaw and angular rate change between frames."""
    forward: float
    lateral: float
    heading: float
    kp: float = 2.9
    kd: float = .18
    limit: float = 1.6
    bias: float = 0.
    brake_band: float = 0.

    def turn(self, yaw, rate):
        error = wrap(self.heading - yaw)
        turn = self.kp * error + self.bias - self.kd * rate
        if self.brake_band and (abs(error) <= self.brake_band or turn * error < 0.):
            return 0.
        return float(np.clip(turn, -self.limit, self.limit))


def motor_action(translation, turn):
    raw = (WHEEL @ np.r_[translation, .11 * turn]) * (237. / .32)
    pwm = np.where(abs(raw) >= 3., raw + 18 * np.sign(raw), 0.)
    return {"motor_pwm": np.rint(np.clip(pwm, -255, 255)).astype(int).tolist()}

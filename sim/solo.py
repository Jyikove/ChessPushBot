"""MuJoCo single-car collection benchmark, using the same policy as a duel."""
import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM / "runtime"))
from duel_physics import HZ, CAMERA_STEPS, CONTROL_STEPS, STARTS
from match_referee import score
from physics import Physics
from piece_spec import SPAWN_Z_M
from policies.collection_chess import Policy
from referee import sample_central_layout, sample_solo_layout
from room_appearance import PRESETS

PERIOD = CONTROL_STEPS / HZ


class Judge:
    """Read contacts only for scoring. No ground-truth XY goes to the policy."""
    done = False

    def __init__(self, env):
        self.env = env
        self.floor = env.m.geom("floor").id
        self.piece = {int(body): i for i, body in enumerate(env.pieces)}
        self.floor_contact = np.zeros(len(env.pieces), dtype=bool)

    def update(self, time_s, poses):
        self.floor_contact.fill(False)
        for contact in self.env.d.contact:
            a, b = contact.geom1, contact.geom2
            if self.floor in (a, b):
                index = self.piece.get(int(self.env.m.geom_bodyid[b if a == self.floor else a]))
                if index is not None:
                    self.floor_contact[index] = True

    def result(self):
        env = self.env
        return score(env.d.xpos[env.pieces], env.d.xmat[env.pieces].reshape(-1, 3, 3)[:, :, 2],
                     self.floor_contact)


def play(args, out):
    camera = json.loads((SIM / "resources/camera/camera_profile.json").read_text())
    sample = sample_solo_layout if args.layout == "field" else sample_central_layout
    xy = sample(args.seed)
    positions = np.column_stack((xy, np.full(len(xy), SPAWN_Z_M)))
    policy = Policy(dict(side="A", camera=camera, random_seed=2*args.seed))
    counts = Counter()
    with (closing(Physics(dict(camera=camera), positions, car=STARTS["A"], appearance=args.appearance)) as env,
          (out / "controls.jsonl").open("x") as trace,
          policy.start_exception_monitor(lambda: env.time, handle_exceptions=True)):
        judge = Judge(env)
        dof = int(env.m.jnt_dofadr[env.m.body_jntadr[env.car]])
        for _ in range(round(args.seconds / PERIOD)):
            if env.steps % CAMERA_STEPS == 0:
                rgb, stamp = env.render(), env.time
            action = policy.act(dict(time_s=env.time, dt_s=PERIOD, reset_id=0, rgb=rgb,
                                     image_time_s=stamp, yaw_from_start_rad=env.pose()["yaw_rad"],
                                     gyro_z_rad_s=float(env.d.qvel[dof + 5]),
                                     accel_x_m_s2=tuple(env.accel_windows[0])))
            reports, recovery = policy.drain_exception_tick()
            counts[policy.phase] += 1
            row = dict(t=env.time, phase=policy.phase, pwm=action["motor_pwm"],
                       exceptions=[asdict(r) for r in reports], recovery=recovery)
            trace.write(json.dumps(row) + "\n")
            env.step(action, judge)
        return dict(seed=args.seed, layout=args.layout, appearance=args.appearance, elapsed_s=env.time,
                    initial_xyz_m=positions.tolist(), terminal=judge.result(), phase_ticks=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--layout", choices=("central", "field"), default="central")
    parser.add_argument("--appearance", choices=tuple(PRESETS), default="overcast")
    parser.add_argument("--seconds", type=int, default=120)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 120:
        parser.error("duration must be 1–120 seconds")
    root = Path(os.environ.get("SIM_ARTIFACTS_ROOT", SIM.parent.parent / "三维仿真")).resolve()
    out = (root / "报告" / datetime.now().strftime(f"solo-{args.seed}-%Y%m%d-%H%M%S-%f")).resolve()
    if out.is_relative_to(SIM.parent):
        parser.error("simulation outputs must be outside the repository")
    out.mkdir(parents=True)
    cv2.setNumThreads(1)
    result = play(args, out)
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(out, result["elapsed_s"], result["terminal"]["A"]["points"])


if __name__ == "__main__":
    main()

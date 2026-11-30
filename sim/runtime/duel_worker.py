"""JSON-lines subprocess boundary for local strategy code."""
import base64
from contextlib import ExitStack, redirect_stdout
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from core import validate_action


def state_label(policy):
    phase = getattr(policy, "phase", None)
    if not isinstance(phase, str):
        steps,stage = getattr(policy, "steps", ()),getattr(policy, "stage", None)
        if not isinstance(steps, (list,tuple)) or not isinstance(stage, int):
            return "UNAVAILABLE"
        phase = getattr(steps[stage], "phase", "UNAVAILABLE") if 0<=stage<len(steps) else "DONE"
    if phase in ("scoop","deliver") and getattr(policy,"yield_since",None) is not None:
        phase += " / YIELD"
    return str(phase).upper()[:50]


def main(path):
    with ExitStack() as stack:
        serve(path, stack)


def serve(path, stack):
    path = Path(path).resolve()
    sys.path.insert(0,str(path.parent))
    spec = importlib.util.spec_from_file_location("active_strategy", path)
    module = importlib.util.module_from_spec(spec)
    with redirect_stdout(sys.stderr):
        spec.loader.exec_module(module)
        setup = json.loads(sys.stdin.readline())
        uses_odometry = getattr(module.Policy, "uses_wheel_odometry", True)
        if not uses_odometry:
            for key in ("starting_xy_m", "goal_xyxy_m"):
                setup.pop(key, None)
        policy = module.Policy(setup)
    simulation_time = 0.
    monitor = None
    handles_exceptions = hasattr(policy, "drain_exception_tick")
    if hasattr(policy, "start_exception_monitor"):
        options = {"handle_exceptions": True} if handles_exceptions else {}
        monitor = stack.enter_context(policy.start_exception_monitor(lambda: simulation_time, **options))
    print('{"ready":true}',flush=True)
    image = None
    image_time = None
    for line in sys.stdin:
        observation = json.loads(line)
        simulation_time = observation["time_s"]
        if not uses_odometry:
            observation.pop("encoder_m", None)
        encoded = observation.pop("camera_png")
        if encoded is not None:
            bgr = cv2.imdecode(np.frombuffer(base64.b64decode(encoded),np.uint8),cv2.IMREAD_COLOR)
            image = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            image.setflags(write=False)
            image_time = observation["time_s"]
        observation.update(rgb=image,image_time_s=image_time)
        with redirect_stdout(sys.stderr):
            action = policy.act(observation)
            overlay = policy.video_overlay() if setup.get("video_debug") and hasattr(policy, "video_overlay") else None
        validate_action(action)
        result = dict(action=action, state=state_label(policy))
        if monitor is not None:
            if handles_exceptions:
                reports, recovery = policy.drain_exception_tick()
                if recovery:
                    result["recovery"] = recovery
            else:
                monitor.synchronize()
                reports = monitor.drain()
            if reports:
                result["exceptions"] = [asdict(report) for report in reports]
        if overlay is not None:
            result["overlay"] = overlay
        print(json.dumps(result),flush=True)


if __name__=="__main__":
    main(sys.argv[1])

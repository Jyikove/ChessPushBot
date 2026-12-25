"""Run the reactive chess controller with Raspberry Pi sensors and motor board."""
from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time
from uuid import uuid4

from chessbot.camera import Camera
from chessbot.drive import Drive, STOP
from chessbot.imu import Imu
from chessbot.motor import Motors
from chessbot.runtime import Runtime, SensorFrame
from chessbot.watchdog import ExceptionMonitor, load_profiles

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text())


def write(log, **record):
    log.write(json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n")


def config_path(value):
    return HERE / Path(value).expanduser()


def run(mode, settings, cfg, camera_profile, drive, model, debug_port=None):
    from chessbot.vision import Vision

    test = mode == "test"
    mode_settings = settings["modes"][mode]
    seconds = mode_settings["seconds"]
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    precision = settings["yolo_precision"]
    threads = settings["yolo_threads"]
    if type(threads) is not int or threads < 1:
        raise ValueError("yolo_threads must be a positive integer")
    vision = Vision(cfg, camera_profile, model, precision=precision, threads=threads)
    preview = recorder = stepper = stream = None
    if test:
        from chessbot.test_mode import TestStepper
        stepper = TestStepper()
    controller = Runtime(cfg, vision, drive, settings["max_camera_age_s"],
                         settings["max_imu_age_s"], mode_settings["one_cycle"], stepper)
    exception_profile = load_profiles()["reactive"]
    cam = Camera(settings["camera_device"], settings["camera_fps_requested"],
                 preserve_mjpeg=debug_port is not None)
    imu = Imu(settings["imu_device"], settings["imu_baud"], settings["R_body_imu"])
    output = config_path(settings["log_dir"]) / f"{datetime.now():%Y%m%d_%H%M%S}_{mode}_{uuid4().hex[:6]}"
    output.mkdir(parents=True, exist_ok=False)
    output.joinpath("config_snapshot.json").write_text(
        json.dumps(dict(mode=mode, drive=not test, pi=settings, policy=cfg, camera=camera_profile,
                        calibration=load(config_path(settings["wheel_profile"])), model_dir=str(model),
                        yolo_precision=precision, yolo_threads=threads,
                        exception_detection=exception_profile),
                   indent=2, ensure_ascii=False) + "\n")

    if test:
        print(f"TEST | Motors off | Ctrl+C to stop | Log: {output}", flush=True)
    reason = "interrupted"
    sequence = -1
    last_tick = -math.inf
    start = None
    skip_pending = False
    with ((output / "ticks.jsonl").open("x", buffering=1) as log,
          (output / "exceptions.jsonl").open("x", buffering=1) as exception_log,
          ExitStack() as stack):
        monitor = stack.enter_context(ExceptionMonitor(exception_profile))
        controller.bind_exception_monitor(monitor)
        startup_deadline = time.monotonic() + settings["startup_timeout_s"]

        def log_exceptions():
            for report in controller.drain_exceptions():
                write(exception_log, **asdict(report))

        motors = None
        try:
            if debug_port is not None:
                from chessbot.debug_stream import DebugStream
                stream = stack.enter_context(DebugStream(debug_port))
                print(f"Debug stream: 127.0.0.1:{stream.port}", flush=True)
            cam.start()
            stack.callback(cam.close)
            imu.start()
            stack.callback(imu.close)
            if test and stream is None:
                from chessbot.preview import Preview
                preview = Preview(settings["preview"])
                stack.callback(preview.close)
            elif mode == "record-run":
                from chessbot.recorder import Recorder
                recorder = stack.enter_context(Recorder(output, settings["recording"]))
            while not stop.is_set():
                log_exceptions()
                if preview:
                    skip, exit_reason = preview.poll()
                    skip_pending = skip_pending or skip
                    if exit_reason:
                        reason = exit_reason
                        break
                image = cam.latest(after=sequence, timeout=settings["camera_poll_timeout_s"])
                inertial = imu.latest(after=last_tick)
                now = time.monotonic()
                camera_age = math.inf if image is None else now-image.time
                imu_age = math.inf if inertial is None else now-inertial.time
                if start is None:
                    if (camera_age > settings["max_camera_age_s"]
                            or imu_age > settings["max_imu_age_s"]):
                        if now >= startup_deadline:
                            raise RuntimeError("camera or stationary IMU startup timed out")
                        continue
                    start = now
                    if not test and not stop.is_set():
                        motors = stack.enter_context(Motors(settings["motor_command_timeout_s"]))
                if seconds is not None and now-start >= seconds:
                    reason = "time_limit"
                    break
                if (imu_age > settings["max_imu_age_s"]
                        or (image is None and now-last_tick > settings["max_camera_age_s"])):
                    raise RuntimeError("sensor stream expired")
                if image is None:
                    continue
                sequence = image.sequence
                frame = SensorFrame(image.time, inertial.time, image.bgr, inertial.yaw_rad,
                                    inertial.gyro_z_rad_s, inertial.acceleration,
                                    inertial.horizontal_rms)
                old_events = len(controller.policy.events)
                vel, pwm, obs = controller.tick(now, frame, skip=skip_pending)
                skip_pending = False
                finished = time.monotonic()
                if motors is not None:
                    if (finished-image.time > settings["max_camera_age_s"]
                            or finished-inertial.time > settings["max_imu_age_s"]):
                        motors.apply(STOP)
                        raise RuntimeError("sensor observation expired during inference")
                    motors.apply(STOP if stop.is_set() else pwm)
                last_tick = now
                state = controller.policy.state
                if obs:
                    if preview:
                        preview.show(controller.preview_image, obs, state)
                    if recorder:
                        recorder.add(image.time, controller.preview_image, obs, state)
                observation = asdict(obs) if obs is not None else None
                if stream is not None:
                    stream.publish(image, yaw_rad=inertial.yaw_rad, imu_time=inertial.time,
                                   state=state, processing_ms=(finished-now)*1000,
                                   observation=observation)
                write(log, time=now, elapsed_s=now-start, camera_time=image.time,
                      camera_sequence=sequence, imu_time=inertial.time,
                      processing_ms=(finished-now)*1000, state=state,
                      magnetic_yaw_rad=inertial.magnetic_yaw_rad,
                      observation=observation, velocity=vel, pi_pwm=pwm,
                      events=controller.policy.events[old_events:])
                if controller.stop_reason:
                    reason = controller.stop_reason
                    break
        except (RuntimeError, OSError, ValueError) as error:
            reason = f"fault: {error}"
        finally:
            monitor.close()
            log_exceptions()
            write(log, time=time.monotonic(), stop_reason=reason, pi_pwm=STOP)
    failed = reason.startswith("fault:") or reason in ("policy_fault", "invalid_or_stale_sensor")
    if test or failed:
        print(f"Stopped: {reason} | Log: {output}", file=sys.stderr if failed else sys.stdout, flush=True)
    return int(failed)


def main():
    parser = ArgumentParser(prog="chess")
    parser.add_argument("mode", choices=("test", "run", "record-run", "console"))
    parser.add_argument("--debug-stream", type=int, metavar="PORT",
                        help="enable the local diagnostics stream, e.g. port 8765")
    args = parser.parse_args()
    mode = args.mode
    if args.debug_stream is not None:
        if not 1 <= args.debug_stream <= 65535:
            parser.error("debug stream port must be within 1–65535")
        if mode in ("record-run", "console"):
            parser.error("use 'run --debug-stream PORT' for remote live diagnostics")
    try:
        settings = load(HERE / "config/pi.local.json")
        if mode == "console":
            from chessbot.console_pi import serve
            with ExitStack() as stack:
                drive = Drive(config_path(settings["wheel_profile"]),
                              settings["pwm_55_wheel_speed_m_s_provisional"],
                              settings["yaw_arm_m_provisional"], fast_pwm=settings.get("console_max_pwm", 100))
                return serve(stack, settings, load(config_path(settings["camera_profile"])), drive)
        seconds = settings["modes"][mode]["seconds"]
        if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("mode seconds must be positive or null")
        drive = Drive(config_path(settings["wheel_profile"]),
                      settings["pwm_55_wheel_speed_m_s_provisional"],
                      settings["yaw_arm_m_provisional"])
        return run(mode, settings, load(config_path(settings["policy_profile"])),
                   load(config_path(settings["camera_profile"])), drive,
                   config_path(settings["model_dir"]), debug_port=args.debug_stream)
    except (RuntimeError, OSError, ValueError, TypeError, KeyError, ImportError) as error:
        print(f"Chess {mode}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Run a 120-second two-car match and optionally swap policies on the same layout."""
import argparse
import base64
from contextlib import ExitStack
import datetime
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread

os.environ.setdefault("MUJOCO_GL","glfw")
import cv2
import numpy as np

SIM = Path(__file__).resolve().parent
sys.path.insert(0,str(SIM/"runtime"))
from core import validate_action
from duel_physics import CAMERA_STEPS, CONTROL_STEPS, HZ, HEADINGS, STARTS, DuelPhysics
from field_spec import FIELD_DEPTH_M, FIELD_WIDTH_M, bounds
from duel_video import DuelVideo, HEIGHT as VIDEO_HEIGHT, WIDTH as VIDEO_WIDTH
from room_appearance import PRESETS
from shape_runtime import Detector,postprocess,prepare
from video_settings import RECORDING_TIMEZONE, VIDEO_FPS, recording_label


class Worker:
    def __init__(self, policy, log, timeout, checkpoint):
        self.policy=policy
        self.timeout=timeout
        self.checkpoint=checkpoint
        self.log=log
        self.responses=Queue()
        self.requests=Queue()

    def __enter__(self):
        self.proc=subprocess.Popen([sys.executable,"-B",str(SIM/"runtime/duel_worker.py"),str(self.policy)],
                                   cwd=self.policy.parent,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                   stderr=self.log,text=True)
        def drain():
            for line in self.proc.stdout:
                self.responses.put(line)
            self.responses.put(None)
        self.reader=Thread(target=drain,daemon=True)
        self.reader.start()
        def send_pending():
            while (line:=self.requests.get()) is not None:
                try:
                    self.proc.stdin.write(line)
                    self.proc.stdin.flush()
                except (BrokenPipeError,ValueError):
                    self.responses.put(None)
                    break
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
        self.writer=Thread(target=send_pending,daemon=True)
        self.writer.start()
        return self

    def __exit__(self,*_):
        self.requests.put(None)
        try:
            self.proc.wait(timeout=.5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.reader.join(timeout=1.)
        self.writer.join(timeout=1.)
        self.proc.stdout.close()

    def send(self,value):
        self.requests.put(json.dumps(value,separators=(",",":"))+"\n")

    def receive(self):
        try:
            reply=self.responses.get(timeout=self.timeout)
        except Empty as error:
            raise RuntimeError(f"Strategy timed out: {self.policy}; see its log") from error
        if reply is None:
            raise RuntimeError(f"Strategy exited: {self.policy}; see its log")
        return json.loads(reply)


def revision(policy):
    def read(*args):
        return subprocess.run(["git","-C",str(policy.parent),*args],capture_output=True,text=True)
    head=read("rev-parse","HEAD")
    if head.returncode:
        return dict(file=str(policy),sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),git_commit=None)
    root=Path(read("rev-parse","--show-toplevel").stdout.strip())
    status=read("status","--short").stdout.splitlines()
    return dict(file=str(policy),sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),
                git_commit=head.stdout.strip(),git_root=str(root),git_dirty=bool(status))


def encode(image):
    ok,png=cv2.imencode(".png",image[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1])
    if not ok:
        raise RuntimeError("Could not encode onboard camera frame")
    return base64.b64encode(png).decode("ascii")


def play(args, policies, strategy_ids, name, report, videos, camera, *, video_filename=None):
    directory=report/name
    directory.mkdir()
    env=DuelPhysics(camera,args.seed,args.appearance)
    try:
        with ExitStack() as stack:
            trace=stack.enter_context((directory/"controls.jsonl").open("w"))
            score_trace=stack.enter_context((directory/"score_timeline.jsonl").open("w"))
            motion_trace=stack.enter_context((directory/"motion_trace.jsonl").open("w"))
            def record_motion():
                poses=[env.d.xpos[body,:2].tolist()+[env.sensor_packet(i)["yaw_from_start_rad"]]
                       for i,body in enumerate(env.cars)]
                motion_trace.write(json.dumps(dict(t=env.time,reset_id=env.epoch,poses=poses,
                                                   cars_touching=env.contact))+"\n")
            workers=[]
            for side, policy in zip("AB",policies,strict=True):
                log=stack.enter_context((directory/f"strategy_{side}.log").open("w"))
                workers.append(stack.enter_context(Worker(policy,log,args.policy_timeout,revision(policy))))
            for side, worker, strategy in zip("AB",workers,strategy_ids,strict=True):
                options=dict(getattr(args,"strategy_setup",{}).get(strategy,{}))
                options.setdefault("sim_vehicle_deadlock", True)
                options.setdefault("deadlock_escape_experiment", True)
                worker.send(dict(protocol_version=1,side=side,starting_xy_m=STARTS[side][:2],
                                 starting_yaw_rad=HEADINGS[side],goal_xyxy_m=bounds("goal_"+side),
                                 field_size_m=[FIELD_WIDTH_M,FIELD_DEPTH_M],camera=camera,
                                 motor_order=["FL","FR","RL","RR"],video_debug=args.video,
                                 random_seed=2*args.seed+(side=="B"), **options))
            faults={}
            for side, worker in zip("AB",workers,strict=True):
                try:
                    if worker.receive()!={"ready":True}:
                        raise ValueError("Invalid worker handshake")
                except (ValueError,RuntimeError) as error:
                    faults[side]=dict(time_s=env.time,error=str(error))
            encoder=None
            detector=None
            composition=None
            video_frames=0
            video_step=HZ//VIDEO_FPS
            assert HZ%VIDEO_FPS==0
            if args.video:
                composition=DuelVideo(env)
                detector=Detector(SIM/"resources/detector",(416,320),threads=1)
                telemetry_trace=stack.enter_context((directory/"video_telemetry.jsonl").open("w"))
                videos.mkdir(parents=True,exist_ok=True)
                video_path=videos/(video_filename or f"{name}.mp4")
                encoder=stack.enter_context(subprocess.Popen([
                    "ffmpeg","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}","-r",str(VIDEO_FPS),
                    "-i","-","-c:v","libx264","-preset","veryfast","-pix_fmt","yuv420p",
                    "-movflags","+faststart",
                    str(video_path)],stdin=subprocess.PIPE))
                stack.callback(encoder.stdin.close)

            def record_video():
                nonlocal video_frames
                if env.steps%video_step==0:
                    frame=composition.frame(video_images,env.render(True),env.scoreboard(),
                                            env,telemetry,video_frames)
                    encoder.stdin.write(frame.tobytes())
                    video_frames+=1

            for tick in range(120*HZ//CONTROL_STEPS):
                record_motion()
                fresh=env.steps%CAMERA_STEPS==0
                images=[env.render(camera=cam) for cam in ("onboard","onboard_B")] if fresh else [None,None]
                for slot,(side,worker) in enumerate(zip("AB",workers,strict=True)):
                    if side not in faults:
                        worker.send(env.sensor_packet(slot,encode(images[slot]) if fresh else None))
                actions,states,overlays=[],[],[]
                exceptions={}
                recovery={}
                for side,worker in zip("AB",workers,strict=True):
                    action={"motor_pwm":[0]*4}
                    state="FAULT"
                    overlay=None
                    if side not in faults:
                        try:
                            candidate=worker.receive()
                            validate_action(candidate["action"])
                            state=candidate["state"]
                            action=candidate["action"]
                            overlay=candidate.get("overlay")
                            if reports := candidate.get("exceptions"):
                                exceptions[side]=reports
                            if decisions := candidate.get("recovery"):
                                recovery[side]=decisions
                        except (ValueError,RuntimeError,KeyError,TypeError) as error:
                            faults[side]=dict(time_s=env.time,error=str(error))
                    actions.append(action)
                    states.append(state)
                    overlays.append(overlay)
                control_record=dict(t=env.time,reset_id=env.epoch,actions=actions,states=dict(zip("AB",states)))
                if exceptions:
                    control_record["exceptions"]=exceptions
                if recovery:
                    control_record["recovery"]=recovery
                trace.write(json.dumps(control_record)+"\n")
                if fresh:
                    points=env.scoreboard()
                    score_trace.write(json.dumps(dict(t=env.time,score={s:points[s]["points"] for s in "AB"},
                                                      pieces={s:[p["instance_id"] for p in points[s]["pieces"]] for s in "AB"}))+"\n")
                    if encoder:
                        video_images=images
                        telemetry={}
                        for slot,(side,image,state) in enumerate(zip("AB",images,states,strict=True)):
                            mat,transform=prepare(image[:,:,::-1],(416,320))
                            raw,_=detector.forward(mat)
                            heading=env.sensor_packet(slot)["yaw_from_start_rad"]+HEADINGS[side]
                            speed,accel=composition.kinematics(env,slot)
                            telemetry[side]=dict(state=state,heading_deg=(np.rad2deg(heading)+180)%360-180,
                                                 speed_m_s=speed,longitudinal_accel_m_s2=accel,
                                                 yolo=postprocess(raw,transform))
                            if overlays[slot] is not None:
                                telemetry[side]["overlay"]=overlays[slot]
                        telemetry_trace.write(json.dumps(dict(t=env.time,**telemetry))+"\n")
                if encoder:
                    for slot,(side,state,overlay) in enumerate(zip("AB",states,overlays,strict=True)):
                        telemetry[side]["state"]=state
                        heading=env.sensor_packet(slot)["yaw_from_start_rad"]+HEADINGS[side]
                        telemetry[side]["heading_deg"]=(np.rad2deg(heading)+180)%360-180
                        display = telemetry[side].setdefault("overlay", {})
                        display["orbit_retry"] = bool(overlay and overlay.get("orbit_retry"))
                        for key in ("recovery_phase", "vehicle_recovery_phase"):
                            if overlay and key in overlay:
                                display[key] = overlay[key]
                            else:
                                display.pop(key, None)
                    first_frame=(env.steps+video_step-1)//video_step
                    for side,reports in exceptions.items():
                        composition.alerts.add(side,reports,first_frame)
                    record_video()
                env.controls(actions,after_substep=record_video if encoder else None)
                if (tick+1)%300==0:
                    print(name,f"{env.time:.0f}s",flush=True)
            assert env.time==120.
            if encoder:
                assert video_frames==120*VIDEO_FPS
            record_motion()
            at_horn=env.scoreboard()
            settle_seconds,settled=env.settle()
            terminal=env.scoreboard()
            final_a,final_b=(terminal[s]["points"] for s in "AB")
            result=dict(seed=args.seed,appearance=args.appearance,net_seconds=env.time,
                        camera_exposure_ms=env.camera_exposure_ms,
                        policy_by_color=dict(zip(("red","white"),strategy_ids,strict=True)),
                        strategies={side:w.checkpoint for side,w in zip("AB",workers,strict=True)},
                        at_horn=at_horn,terminal=terminal,settled=settled,settle_seconds=settle_seconds,
                        status="verified" if settled else "unsettled",
                        winner=("A" if final_a>final_b else "B" if final_b>final_a else "draw") if settled else None,
                        collisions=env.collisions,contact_seconds=env.contact_steps/HZ,
                        strategy_faults=faults,
                        referee_resets=env.resets,minimum_car_center_distance_m=env.min_distance,
                        layout_xy_m=env.layout)
        if args.video:
            result["video_path"] = str(video_path)
        if encoder and encoder.returncode:
            raise RuntimeError("ffmpeg failed")
    finally:
        env.close()
    (directory/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(name,final_a,final_b,"collisions",len(result["collisions"]),result["status"],flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a",type=Path,default=SIM/"policies/behind_pile.py")
    parser.add_argument("--b",type=Path,default=SIM/"policies/behind_pile.py")
    parser.add_argument("--seed",type=int,default=77)
    parser.add_argument("--appearance",choices=list(PRESETS),default="overcast")
    parser.add_argument("--policy-timeout",type=float,default=2.)
    parser.add_argument("--swap",action="store_true")
    parser.add_argument("--video",action="store_true")
    parser.add_argument("--home-zone-model",type=Path,help="Compact NCNN field graph directory or stem for compatible policies")
    parser.add_argument("--timed",choices=("A","B"),help="Enable match-clock target ranking for one flow policy")
    args=parser.parse_args()
    if args.policy_timeout<=0 or not np.isfinite(args.policy_timeout):
        parser.error("policy timeout must be positive and finite")
    policies=tuple(p.resolve(strict=True) for p in (args.a,args.b))
    args.strategy_setup={}
    for identity in "AB":
        options={}
        if args.home_zone_model is not None:
            options["home_zone_model"]=str(args.home_zone_model.resolve())
        if args.timed==identity:
            options["timed_strategy"]=True
        args.strategy_setup[identity]=options
    cv2.setNumThreads(1)
    started_at=datetime.datetime.now(RECORDING_TIMEZONE)
    tag=started_at.strftime(f"duel-{args.seed}-%Y%m%d-%H%M%S-%f")
    video_label=recording_label(started_at,"双车",f"种子{args.seed}")
    artifacts=Path(os.environ.get("SIM_ARTIFACTS_ROOT",SIM.parent.parent/"三维仿真")).resolve()
    if artifacts.is_relative_to(SIM.parent):
        parser.error("simulation outputs must be outside the repository")
    report=artifacts/"报告"/tag
    video=artifacts/"视频"/f"{video_label} {started_at:%H%M%S-%f}"
    report.mkdir(parents=True)
    camera=json.loads((SIM/"resources/camera/camera_profile.json").read_text())
    strategy_ids=("A","B")
    runs=[play(args,policies,strategy_ids,"leg1",report,video,camera,
               video_filename=f"{video_label} 第1局.mp4")]
    if args.swap:
        runs.append(play(args,policies[::-1],strategy_ids[::-1],"leg2",report,video,camera,
                         video_filename=f"{video_label} 第2局.mp4"))
    totals={}
    if all(r["settled"] for r in runs):
        for i,label in enumerate(("first_policy","second_policy")):
            totals[label]=sum(r["terminal"]["AB"[(i+leg)%2]]["points"] for leg,r in enumerate(runs))
    meta=dict(engine=revision(SIM/"duel.py"),mujoco_version=sys.modules["mujoco"].__version__,
              legs=runs,policy_totals=totals)
    (report/"match.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n")
    print(report,totals,flush=True)


if __name__=="__main__":
    main()

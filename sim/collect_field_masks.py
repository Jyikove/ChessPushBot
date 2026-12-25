"""Render exact visible field semantics and wall/floor seams for model training."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

SIM = Path(__file__).resolve().parent
sys.path[:0] = [str(SIM), str(SIM / "runtime")]

import cv2
import mujoco
import numpy as np

from camera_alignment_adapter import load_profile
from duelbot.modeling.field_labels import FIELD_CLASSES, IGNORE_LABEL
from field_spec import FIELD_DEPTH_M, FIELD_WIDTH_M, bounds
from physics import Physics
from piece_spec import RADIUS_M, SPAWN_Z_M

CONTENT_SIZE = (416, 312)
PAD = 4
SCENARIOS = ("goal_A", "goal_B", "start_A", "start_B", "pieces", "boundary", "unmarked", "mixed")
APPEARANCES = ("overcast", "window-sun", "warm-room", "baseline")
REGIONS = {"side_A": "red_start", "side_B": "blue_start", "goal_A": "red_goal",
           "goal_B": "blue_goal", "pieces": "central_placement"}
AIM_REGIONS = ("goal_A", "goal_B", "start_A", "start_B", "pieces")
FIELD_SIZE = np.array((FIELD_WIDTH_M, FIELD_DEPTH_M))


def sample_pose(rng, scenario):
    if scenario in AIM_REGIONS:
        x0, y0, x1, y1 = bounds(scenario)
        target = rng.uniform((x0, y0), (x1, y1))
    elif scenario == "boundary":
        side = rng.integers(4)
        target = rng.uniform(.15, FIELD_SIZE - .15)
        target[side // 2] = (FIELD_SIZE[side // 2] - .015) if side % 2 else .015
    elif scenario == "unmarked":
        target = np.array((rng.uniform(.6, 2.4), rng.choice((.3, 1.7))))
    else:
        target = rng.uniform(.04, FIELD_SIZE - .04)

    for _ in range(150):
        yaw = rng.uniform(-math.pi, math.pi)
        distance = rng.uniform(.27, 1.38)
        xy = target - distance*np.array((math.cos(yaw), math.sin(yaw)))
        if np.all((xy >= .205) & (xy <= FIELD_SIZE - .205)):
            return xy, yaw + rng.uniform(-.30, .30), target
    raise RuntimeError(f"Cannot sample a valid pose for {scenario}")


def quaternion(yaw):
    return (math.cos(yaw/2), 0., 0., math.sin(yaw/2))


class Scene:
    def __init__(self, env, focal):
        self.env = env
        self.model, self.data = env.m, env.d
        self.camera = self.model.camera("onboard").id
        self.car = self.address(env.car)
        self.opponent = self.address(self.model.body("car_B").id)
        self.pieces = [self.address(body) for body in env.pieces]
        self.car_z = self.data.qpos[self.car+2].item()
        mapping = cv2.resize(env.map, CONTENT_SIZE, interpolation=cv2.INTER_NEAREST_EXACT)
        self.u, self.v = np.rint(mapping).astype(int).transpose(2, 0, 1)
        self.rays = np.stack(((self.u+.5-640)/focal, (480-self.v-.5)/focal,
                              -np.ones(self.u.shape)), axis=-1)
        self.floor_id = self.model.geom("field_pdf_visual").id
        self.geom_labels = np.zeros(self.model.ngeom + 1, np.uint8)
        for g in range(self.model.ngeom):
            name = self.model.geom(g).name
            owner = self.model.body(int(self.model.geom_bodyid[g])).name
            if name.startswith("wall_"):
                self.geom_labels[g+1] = FIELD_CLASSES.index("wall")
            elif owner.startswith(("piece_", "car", "pan_", "tilt_")):
                self.geom_labels[g+1] = IGNORE_LABEL

    def address(self, body):
        return int(self.model.jnt_qposadr[self.model.body_jntadr[body]])

    def set_pose(self, address, xy, yaw, z):
        self.data.qpos[address:address+7] = (*xy, z, *quaternion(yaw))

    def arrange(self, rng, xy, yaw, target):
        self.set_pose(self.car, xy, yaw, self.car_z)
        other = np.array((-5., -5.))
        if rng.random() < .25:
            proposal = target + rng.normal(0., .23, 2)
            if np.all((proposal > .21) & (proposal < FIELD_SIZE - .21)) and np.linalg.norm(proposal-xy) > .38:
                other = proposal
        self.set_pose(self.opponent, other, rng.uniform(-math.pi,math.pi), self.car_z)
        count = int(rng.choice((0, 8, 16, 24, 32), p=(.16, .14, .18, .17, .35)))
        clustered = rng.random() < .65
        positions = []
        hidden = (-4., -4.)
        for address in self.pieces:
            position = hidden
            if len(positions) < count:
                for _ in range(80):
                    p = (target+rng.normal(0., .19, 2) if clustered and rng.random() < .82
                         else rng.uniform(.04, FIELD_SIZE-.04))
                    if (np.all((p > .038) & (p < FIELD_SIZE-.038))
                            and min(np.linalg.norm(p-xy),np.linalg.norm(p-other)) > .24
                            and all(np.linalg.norm(p-old) > 2*RADIUS_M+.002 for old in positions)):
                        position = p
                        positions.append(p)
                        break
            self.set_pose(address, position, rng.uniform(-math.pi, math.pi), SPAWN_Z_M)
        self.data.qvel[:] = 0.
        mujoco.mj_forward(self.model, self.data)
        return len(positions), bool(other[0] >= 0)

    def render(self):
        rgb = self.env.render()
        renderer = self.env.renderer
        renderer.update_scene(self.data, camera="onboard", scene_option=self.env.onboard_opt)
        renderer.enable_segmentation_rendering()
        try:
            segmentation = renderer.render()[self.v, self.u]
        finally:
            renderer.disable_segmentation_rendering()
        ids = np.where(segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM),
                       segmentation[..., 0], -1)
        labels = self.geom_labels[ids+1]
        floor = ids == self.floor_id
        labels[floor] = FIELD_CLASSES.index("floor")
        rays = self.rays[floor] @ self.data.cam_xmat[self.camera].reshape(3, 3).T
        origin = self.data.cam_xpos[self.camera]
        world = origin - rays*(origin[2]/rays[:, [2]])
        for region, label in REGIONS.items():
            x0, y0, x1, y1 = bounds(region)
            inside = ((world[:, 0] >= x0) & (world[:, 0] <= x1)
                      & (world[:, 1] >= y0) & (world[:, 1] <= y1))
            pixels = np.flatnonzero(floor)[inside]
            labels.flat[pixels] = FIELD_CLASSES.index(label)
        wall = labels == FIELD_CLASSES.index("wall")
        near_wall = cv2.dilate(wall.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
        seam = (floor & near_wall).astype(np.uint8)
        seam[labels == IGNORE_LABEL] = IGNORE_LABEL
        return rgb, labels, seam


def pad(content, color):
    return cv2.copyMakeBorder(content, PAD, PAD, 0, 0, cv2.BORDER_CONSTANT, value=color)


def save(path, image, encoding):
    if not cv2.imwrite(str(path), image, encoding):
        raise OSError(f"Cannot write {path}")


def collect(out, counts, seeds=None, appearances=APPEARANCES):
    if seeds is None:
        seeds = {"train": 31877, "val": 94153}
    camera_root = SIM/"resources/camera"
    profile, _, focal = load_profile(camera_root)
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=False)
    coverage = {}
    for split in counts:
        for folder in ("images", "regions", "seam"):
            (out/split/folder).mkdir(parents=True)
        coverage[split] = {"images": Counter(), "pixels": Counter(), "scenarios": Counter(),
                           "seam_images": 0, "seam_pixels": 0}
    initial = np.column_stack((np.linspace(.4, 2.6, 32), np.full(32,.6), np.full(32,SPAWN_Z_M)))
    with (out/"samples.jsonl").open("x", buffering=1) as manifest:
        for app_index, appearance in enumerate(appearances):
            with closing(Physics({"camera": profile}, initial, car=(.48,.36,.001),
                                 opponent=((2.68,1.62,.001), math.pi), appearance=appearance)) as env:
                scene = Scene(env, focal)
                for split, count in counts.items():
                    seed = seeds[split]
                    stats = coverage[split]
                    for index in range(app_index, count, len(appearances)):
                        rng = np.random.default_rng(np.random.SeedSequence([seed,index]))
                        scenario = SCENARIOS[(index//len(appearances) + app_index) % len(SCENARIOS)]
                        xy,yaw,target = sample_pose(rng,scenario)
                        chessmen, opponent = scene.arrange(rng,xy,yaw,target)
                        light = (int(rng.integers(56,142)),int(rng.integers(55,150)))
                        if env.room_lighting:
                            env.set_room_lighting(*light)
                        rgb, regions, seam = scene.render()
                        rgb = cv2.resize(rgb,CONTENT_SIZE,interpolation=cv2.INTER_AREA)
                        exposure = float(rng.uniform(.81,1.21))
                        gains = exposure*rng.uniform(.94,1.06,(1,1,3))
                        noise = float(rng.uniform(0., 2.8))
                        rgb = np.clip(np.rint(rgb*gains + rng.normal(0.,noise,rgb.shape)),0,255).astype(np.uint8)
                        blur = int(rng.choice((1,3,5),p=(.72,.22,.06)))
                        if blur > 1:
                            rgb = cv2.blur(rgb,(blur,1))
                        name = f"{index:05d}"
                        paths = {key:f"{split}/{key}/{name}{ext}"
                                 for key, ext in (("images",".jpg"),("regions",".png"),("seam",".png"))}
                        save(out/paths["images"], pad(rgb[:,:,::-1],(114,114,114)), (cv2.IMWRITE_JPEG_QUALITY,95))
                        save(out/paths["regions"], pad(regions,IGNORE_LABEL), (cv2.IMWRITE_PNG_COMPRESSION,3))
                        save(out/paths["seam"], pad(seam,IGNORE_LABEL), (cv2.IMWRITE_PNG_COMPRESSION,3))
                        pixel_counts = {label:int(np.count_nonzero(regions==i))
                                        for i,label in enumerate(FIELD_CLASSES)}
                        seam_count = int(np.count_nonzero(seam==1))
                        stats["images"].update(k for k,n in pixel_counts.items() if n >= 32)
                        stats["pixels"].update(pixel_counts)
                        stats["scenarios"][scenario] += 1
                        stats["seam_images"] += seam_count >= 8
                        stats["seam_pixels"] += seam_count
                        record = dict(split=split,index=index,seed=seed,scenario=scenario,appearance=appearance,
                                      car_xy_m=xy.tolist(),yaw_rad=yaw,aim_xy_m=target.tolist(),chessmen=chessmen,
                                      opponent=opponent,scene_light_percent=light if env.room_lighting else None,
                                      exposure=exposure,white_balance_gain=gains.flatten().tolist(),
                                      noise_std_px=noise,blur_width_px=blur,region_pixels=pixel_counts,
                                      seam_pixels=seam_count,**paths)
                        manifest.write(json.dumps(record,allow_nan=False)+"\n")
                    print(split,appearance,sum(stats["scenarios"].values()),"/",count,flush=True)
    meta = dict(schema=1,input_hw=[320,416],labels=list(FIELD_CLASSES),ignore=IGNORE_LABEL,
                seam=dict(negative=0,positive=1,ignore=IGNORE_LABEL),splits=counts,seeds=seeds,
                appearances=list(appearances),
                start_region="each 400 x 2000 mm side strip minus its goal",
                label_geometry_order=list(REGIONS.items()),
                scene_commit=subprocess.check_output(["git","-C",str(SIM.parent),"rev-parse","HEAD"],text=True).strip(),
                field_sha256=hashlib.sha256((SIM.parent/"assets/field/field.json").read_bytes()).hexdigest(),
                camera_profile_sha256=hashlib.sha256((camera_root/"camera_profile.json").read_bytes()).hexdigest(),
                warp_sha256=hashlib.sha256((camera_root/"warp_map.npz").read_bytes()).hexdigest(),
                dataset_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                mujoco=mujoco.__version__,opencv=cv2.__version__,coverage=coverage)
    (out/"dataset.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--train",type=int,default=1600)
    parser.add_argument("--val",type=int,default=320)
    parser.add_argument("--train-seed",type=int,default=31877)
    parser.add_argument("--val-seed",type=int,default=94153)
    parser.add_argument("--appearance",choices=APPEARANCES,action="append",
                        help="Limit collection to the listed appearance presets")
    args = parser.parse_args()
    if min(args.train,args.val) < 1 or args.out.resolve().is_relative_to(SIM.parent):
        parser.error("Use positive split sizes and a new output directory outside the repository.")
    if min(args.train_seed,args.val_seed) < 0 or args.train_seed == args.val_seed:
        parser.error("Use distinct nonnegative scene seeds.")
    collect(args.out, {"train":args.train,"val":args.val},
            {"train":args.train_seed,"val":args.val_seed}, args.appearance or APPEARANCES)

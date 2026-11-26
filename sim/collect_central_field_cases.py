"""Collect central placement views with clipped, occluded or glare-covered field lines."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sys

from collect_field_masks import (
    CONTENT_SIZE, FIELD_CLASSES, FIELD_SIZE, IGNORE_LABEL, Scene, bounds,
    cv2, load_profile, mujoco, np, pad, Physics, RADIUS_M, save, SIM, SPAWN_Z_M,
)

CASES = ("partial_line", "pile_occlusion", "glare")
PRESETS = ("overcast", "window-sun", "warm-room")
REGION = FIELD_CLASSES.index("central_placement")
CENTRAL_MIN = np.asarray(bounds("pieces")[:2])
CENTRAL_MAX = np.asarray(bounds("pieces")[2:])
FLOOR_CLASSES = (1, 2, 3, 4, 5, 6)


def dash_points():
    """Sample the visible-painted part of the perimeter every 5 mm."""
    points = []
    dashes = np.arange(.0025,.60,.005)
    dashes = dashes[np.mod(dashes,.05)<.03]
    for x in (CENTRAL_MIN[0],CENTRAL_MAX[0]):
        points.extend((x,CENTRAL_MIN[1]+s,0.) for s in dashes)
    for y in (CENTRAL_MIN[1],CENTRAL_MAX[1]):
        points.extend((CENTRAL_MIN[0]+s,y,0.) for s in dashes)
    return np.asarray(points)


def image_dashes(scene, profile, world):
    axes = scene.data.cam_xmat[scene.camera].reshape(3,3)
    camera = (world - scene.data.cam_xpos[scene.camera]) @ axes
    camera = camera[camera[:,2] < -.04] * np.array((1.,-1.,-1.))
    if not len(camera):
        return np.empty((0,2),dtype=int)
    uv,_ = cv2.projectPoints(camera,np.zeros(3),np.zeros(3),
                             np.asarray(profile["K"]),np.asarray(profile["opencv_distortion"]))
    points = np.rint(uv[:,0]*np.asarray(CONTENT_SIZE)/[640,480]).astype(int)
    inside = ((points[:,0]>=1)&(points[:,0]<CONTENT_SIZE[0]-1)
              &(points[:,1]>=1)&(points[:,1]<CONTENT_SIZE[1]-1))
    return points[inside]


def set_scene(scene,rng,case):
    edge = int(rng.integers(4))
    aim = rng.uniform(CENTRAL_MIN,CENTRAL_MAX)
    axis = edge//2
    aim[axis] = (CENTRAL_MIN if edge%2==0 else CENTRAL_MAX)[axis]
    for _ in range(100):
        yaw = rng.uniform(-math.pi,math.pi)
        distance = rng.uniform(.25,.85) if case=="partial_line" else rng.uniform(.33,1.05)
        xy = aim - distance*np.array((math.cos(yaw),math.sin(yaw)))
        if np.all((xy>.23)&(xy<FIELD_SIZE-.23)):
            break
    else:
        raise RuntimeError("No valid central-zone camera pose")
    yaw += rng.uniform(-.30,.30)
    if case != "pile_occlusion":
        scene.arrange(rng,xy,yaw,aim)
    else:
        scene.set_pose(scene.car,xy,yaw,scene.car_z)
        scene.set_pose(scene.opponent,(-5.,-5.),0.,scene.car_z)
        used=[]
        for address in scene.pieces:
            position=(-4.,-4.)
            for _ in range(100):
                p=rng.uniform(CENTRAL_MIN-.08,CENTRAL_MAX+.08)
                if rng.random()<.8:
                    p[axis]=aim[axis]+rng.normal(0.,.075)
                if np.linalg.norm(p-xy) > .245 and all(np.linalg.norm(p-q)>2*RADIUS_M+.002 for q in used):
                    position=p
                    used.append(p)
                    break
            scene.set_pose(address,position,rng.uniform(-math.pi,math.pi),SPAWN_Z_M)
        scene.data.qvel[:] = 0.
        mujoco.mj_forward(scene.model,scene.data)
    return xy, yaw


def add_glare(rgb, mask, dashes, rng):
    yy,xx = np.ogrid[:rgb.shape[0],:rgb.shape[1]]
    center = dashes[int(rng.integers(len(dashes)))]
    sigma_x,sigma_y = rng.uniform(25.,64.),rng.uniform(10.,32.)
    amplitude = rng.uniform(.52,.92)
    coverage = amplitude*np.exp(-.5*(((xx-center[0])/sigma_x)**2+((yy-center[1])/sigma_y)**2))
    coverage *= np.isin(mask,FLOOR_CLASSES)
    rgb = np.rint(rgb*(1.-coverage[...,None]) + coverage[...,None]*np.array((255,252,240)))
    return rgb, int(np.count_nonzero(coverage[dashes[:,1],dashes[:,0]]>.35))


def collect(output, counts):
    output.mkdir(parents=True,exist_ok=False)
    for split in counts:
        for directory in ("images","regions","seam"):
            (output/split/directory).mkdir(parents=True)
    cv2.setNumThreads(1)
    profile,_,focal=load_profile(SIM/"resources/camera")
    initial=np.column_stack((np.linspace(.40,2.60,32),np.full(32,.60),np.full(32,SPAWN_Z_M)))
    dash_world=dash_points()
    summary={split:Counter() for split in counts}
    with (output/"samples.jsonl").open("x",buffering=1) as stream:
        for preset_i,preset in enumerate(PRESETS):
            with closing(Physics({"camera":profile},initial,car=(.48,.36,.001),
                                 opponent=((2.68,1.62,.001),math.pi),appearance=preset)) as env:
                scene=Scene(env,focal)
                for split,count in counts.items():
                    seed={"train":629171,"val":839153}[split]
                    for index in range(preset_i,count,len(PRESETS)):
                        case=CASES[(index//3 + preset_i)%len(CASES)]
                        for attempt in range(160):
                            rng=np.random.default_rng(np.random.SeedSequence([seed,index,attempt]))
                            xy,yaw=set_scene(scene,rng,case)
                            dashes=image_dashes(scene,profile,dash_world)
                            ratio=len(dashes)/len(dash_world)
                            if len(dashes)<5 or (case=="partial_line" and not .09<=ratio<=.55):
                                continue
                            light=(int(rng.integers(55,148)),int(rng.integers(90,183)) if case=="glare"
                                   else int(rng.integers(55,145)))
                            env.set_room_lighting(*light)
                            rgb, region, seam=scene.render()
                            selected=region==REGION
                            if np.count_nonzero(selected)<500:
                                continue
                            xx,yy=dashes.T
                            occluded=np.count_nonzero(region[yy,xx]==IGNORE_LABEL)
                            if case=="pile_occlusion" and (occluded<3 or occluded/len(dashes)<.25):
                                continue
                            if case=="partial_line" and occluded/len(dashes)>.27:
                                continue
                            rgb=cv2.resize(rgb,CONTENT_SIZE,interpolation=cv2.INTER_AREA)
                            lit=0
                            if case=="glare":
                                rgb,lit=add_glare(rgb,region,dashes,rng)
                                if lit<3 or lit/len(dashes)<.18:
                                    continue
                            exposure=rng.uniform(.86,1.15)
                            rgb=np.clip(np.rint(rgb*exposure+rng.normal(0.,rng.uniform(0.,2.),rgb.shape)),0,255).astype(np.uint8)
                            paths={k:f"{split}/{k}/{index:05}{ext}" for k,ext in (
                                ("images",".jpg"),("regions",".png"),("seam",".png"))}
                            save(output/paths["images"],pad(rgb[:,:,::-1],(114,114,114)),(cv2.IMWRITE_JPEG_QUALITY,95))
                            save(output/paths["regions"],pad(region,IGNORE_LABEL),(cv2.IMWRITE_PNG_COMPRESSION,3))
                            save(output/paths["seam"],pad(seam,IGNORE_LABEL),(cv2.IMWRITE_PNG_COMPRESSION,3))
                            row=dict(split=split,index=index,case=case,scenario="pieces",appearance=preset,seed=seed,
                                     attempt=attempt,car_xy_m=xy.tolist(),yaw_rad=yaw,scene_light_percent=light,
                                     exposure=float(exposure),central_pixels=int(selected.sum()),
                                     in_frame_dash_samples=len(dashes),total_dash_samples=len(dash_world),
                                     occluded_dash_samples=int(occluded),glare_dash_samples=lit,**paths)
                            stream.write(json.dumps(row,allow_nan=False)+"\n")
                            summary[split][case]+=1
                            break
                        else:
                            raise RuntimeError(f"No qualifying sample for {split} {index} {case}")
                    print(preset,split,dict(summary[split]),flush=True)
    metadata=dict(schema=1,input_hw=[320,416],labels=FIELD_CLASSES,ignore=IGNORE_LABEL,
                  splits=counts,cases=summary,train_seed=629171,val_seed=839153,
                  glare="window lighting and localized additive image-space glare on visible floor",
                  dash_sample_spacing_m=.005,
                  collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  mujoco=mujoco.__version__)
    (output/"dataset.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--train",type=int,default=720)
    parser.add_argument("--val",type=int,default=180)
    args=parser.parse_args()
    if min(args.train,args.val)<1 or args.out.resolve().is_relative_to(SIM.parent):
        parser.error("Use positive split sizes and a new output directory outside the repository.")
    collect(args.out,{"train":args.train,"val":args.val})

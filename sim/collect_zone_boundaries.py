"""Collect difficult views along the scoring-region and starting-strip boundaries."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

from collect_field_masks import CONTENT_SIZE, FIELD_SIZE, Scene, load_profile, pad, Physics, save, SIM, SPAWN_Z_M
from duelbot.modeling.field_labels import FIELD_CLASSES, IGNORE_LABEL

CASES = ("goal_start", "strip_floor", "occlusion", "glare")
PRESETS = ("overcast", "window-sun", "warm-room", "baseline")
GOALS = (2,3)
STRIPS = (4,5)


def pose(rng,side,edge):
    x = .36 if edge=="goal_start" else .40
    y = rng.choice((.7,1.3)) if edge=="goal_start" else rng.choice((.23,.48,1.53,1.76))
    aim = np.array((x,y))+rng.normal(0.,.045,2)
    if side:
        aim[0]=FIELD_SIZE[0]-aim[0]
    for _ in range(130):
        yaw=rng.uniform(-math.pi,math.pi)
        distance=rng.uniform(.25,1.25)
        xy=aim-distance*np.array((math.cos(yaw),math.sin(yaw)))
        if np.all((xy>.21)&(xy<FIELD_SIZE-.21)):
            return xy,yaw+rng.uniform(-.25,.25),aim
    raise RuntimeError("No valid boundary view")


def boundary(mask,rule,side):
    first=GOALS[side] if rule=="goal_start" else STRIPS[side]
    second=STRIPS[side] if rule=="goal_start" else 1
    raw=(mask==first).astype(np.uint8)
    other=(mask==second).astype(np.uint8)
    kernel=np.ones((9,9),np.uint8)
    border=cv2.dilate(raw,kernel)&cv2.dilate(other,kernel)
    border &= (mask!=IGNORE_LABEL)
    return border!=0, int(raw.sum()),int(other.sum())


def add_glare(rgb,mask,line,rng):
    positions=np.argwhere(line)
    y,x=positions[rng.integers(len(positions))]
    yy,xx=np.ogrid[:line.shape[0],:line.shape[1]]
    angle=rng.uniform(-.8,.8)
    c,s=math.cos(angle),math.sin(angle)
    horizontal=(xx-x)*c+(yy-y)*s
    vertical=-(xx-x)*s+(yy-y)*c
    width=rng.uniform(23.,88.)
    height=rng.uniform(9.,28.)
    light=np.exp(-.5*((horizontal/width)**2+(vertical/height)**2))
    light*=np.isin(mask,(1,2,3,4,5,6))
    weight=np.clip(light*rng.uniform(.50,1.24),0.,1.)
    rgb=rgb*(1-weight[...,None])+weight[...,None]*np.array((255,249,236))
    return rgb, int(np.count_nonzero((weight>=.33)&line))


def collect(out,counts):
    out.mkdir(parents=True,exist_ok=False)
    for split in counts:
        for name in ("images","regions","seam"):
            (out/split/name).mkdir(parents=True)
    cv2.setNumThreads(1)
    profile,_,focal=load_profile(SIM/"resources/camera")
    initial=np.column_stack((np.linspace(.40,2.60,32),np.full(32,.60),np.full(32,SPAWN_Z_M)))
    tally={split:Counter() for split in counts}
    with (out/"samples.jsonl").open("x",buffering=1) as stream:
        for preset_i,preset in enumerate(PRESETS):
            with closing(Physics({"camera":profile},initial,car=(.48,.36,.001),
                                 opponent=((2.68,1.62,.001),math.pi),appearance=preset)) as env:
                scene=Scene(env,focal)
                for split,count in counts.items():
                    seed={"train":211367,"val":492523}[split]
                    for index in range(preset_i,count,len(PRESETS)):
                        block=index//len(PRESETS)
                        case=CASES[(block + preset_i)%len(CASES)]
                        side=(block//len(CASES)+preset_i)%2
                        for attempt in range(100):
                            rng=np.random.default_rng(np.random.SeedSequence([seed,index,attempt]))
                            relation=case if case in ("goal_start","strip_floor") else rng.choice(CASES[:2])
                            xy,yaw,aim=pose(rng,side,relation)
                            chessmen,opponent=scene.arrange(rng,xy,yaw,aim)
                            if case=="occlusion" and chessmen<16:
                                continue
                            light=tuple(map(int,rng.integers(52,155,size=2)))
                            if env.room_lighting:
                                env.set_room_lighting(*light)
                            rgb,regions,seam=scene.render()
                            line,first,second=boundary(regions,relation,side)
                            if min(first,second)<400 or int(line.sum())<100:
                                continue
                            occlusion=(regions==IGNORE_LABEL) & (cv2.dilate(line.astype(np.uint8),np.ones((19,19),np.uint8))!=0)
                            masked=int(occlusion.sum())
                            if case=="occlusion" and masked<75:
                                continue
                            rgb=cv2.resize(rgb,CONTENT_SIZE,interpolation=cv2.INTER_AREA)
                            glare=0
                            if case=="glare":
                                rgb,glare=add_glare(rgb,regions,line,rng)
                                if glare<int(line.sum())*.12:
                                    continue
                            exposure=float(rng.uniform(.81,1.20))
                            cast=rng.uniform(.94,1.06,(1,1,3))
                            rgb=np.clip(np.rint(rgb*exposure*cast+rng.normal(0.,rng.uniform(0.,2.5),rgb.shape)),0,255).astype(np.uint8)
                            paths={k:f"{split}/{k}/{index:05}{ext}" for k,ext in (
                                ("images",".jpg"),("regions",".png"),("seam",".png"))}
                            save(out/paths["images"],pad(rgb[:,:,::-1],(114,114,114)),(cv2.IMWRITE_JPEG_QUALITY,95))
                            save(out/paths["regions"],pad(regions,IGNORE_LABEL),(cv2.IMWRITE_PNG_COMPRESSION,3))
                            save(out/paths["seam"],pad(seam,IGNORE_LABEL),(cv2.IMWRITE_PNG_COMPRESSION,3))
                            row=dict(split=split,index=index,seed=seed,case=case,relation=relation,
                                     scenario="goal_A" if side==0 else "goal_B",side=("red","blue")[side],
                                     appearance=preset,car_xy_m=xy.tolist(),yaw_rad=yaw,chessmen=chessmen,
                                     opponent=opponent,scene_light_percent=light,exposure=exposure,
                                     boundary_pixels=int(line.sum()),occluded_near_boundary=masked,
                                     glare_boundary_pixels=glare,attempt=attempt,**paths)
                            stream.write(json.dumps(row,allow_nan=False)+"\n")
                            tally[split][f"{case}_{row['side']}"]+=1
                            break
                        else:
                            raise RuntimeError(f"No qualifying {case} frame for {split} {index}")
                    print(preset,split,sum(tally[split].values()),flush=True)
    meta=dict(schema=1,input_hw=[320,416],labels=FIELD_CLASSES,ignore=IGNORE_LABEL,
              splits=counts,coverage=tally,train_seed=211367,val_seed=492523,mujoco=mujoco.__version__,
              generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/"dataset.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--train",type=int,default=640)
    parser.add_argument("--val",type=int,default=160)
    a=parser.parse_args()
    if min(a.train,a.val)<1 or a.out.resolve().is_relative_to(SIM.parent):
        parser.error("Use positive split sizes and a new output directory outside the repository")
    collect(a.out,dict(train=a.train,val=a.val))

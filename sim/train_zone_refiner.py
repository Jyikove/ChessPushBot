"""Train a boundary-aware refiner for the four scoring and starting regions."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import train_central_refiner as center
from continue_central_field_head import read_rows, metric
from duelbot.modeling.field_labels import FIELD_CLASSES, IGNORE_LABEL
from duelbot.perception.central_refiner import central_mask
from duelbot.perception.zone_refiner import FrozenFieldWithZones, ZONE_CLASSES, zone_mask

SEED = 808611
NUM_ZONES = len(ZONE_CLASSES)
SAME_SIDE_PAIRS = ((1,3),(2,4))


def pack(mask):
    label = np.stack([mask == key for key in ZONE_CLASSES])
    block = label.reshape(NUM_ZONES,80,4,104,4).mean(axis=(2,4))
    kernel = np.ones((9,9),np.uint8)
    border = np.zeros(mask.shape,bool)
    for goal, start in SAME_SIDE_PAIRS:
        both = cv2.dilate(label[goal].astype(np.uint8),kernel)&cv2.dilate(label[start].astype(np.uint8),kernel)
        border |= both != 0
    border &= mask != IGNORE_LABEL
    intensity = border.reshape(80,4,104,4).mean(axis=(1,3))
    return np.concatenate((block,intensity[None]),axis=0)


def loss_fn(logits, packed, weight):
    y, frontier = packed[:, :NUM_ZONES],packed[:, NUM_ZONES:]
    weighted = y * weight[None,:,None,None] * (1.+3.*frontier)
    cross_entropy = -(logits.log_softmax(dim=1)*weighted).sum()/weighted.sum().clamp_min(1.)
    soft = logits.softmax(dim=1) * y.sum(dim=1,keepdim=True)
    dimensions = (0,2,3)
    dice = (2*(soft*y).sum(dimensions)+1.)/(soft.sum(dimensions)+y.sum(dimensions)+1.)
    return cross_entropy + .55*(1-dice[1:].mean())


@torch.no_grad()
def validate(head, cache, device):
    n=len(cache[0])
    confusion=torch.zeros((NUM_ZONES,NUM_ZONES),device=device)
    head.eval()
    for detail,coarse,rgb,packed in center.base.batches(cache,torch.arange(n),24,device):
        logits=head(detail,coarse,rgb)
        prediction=F.one_hot(logits.argmax(1),NUM_ZONES).float().reshape(-1,NUM_ZONES)
        truth=packed[:,:NUM_ZONES].permute(0,2,3,1).reshape(-1,NUM_ZONES)
        confusion+=truth.T@prediction
    return center.base.ious(confusion.cpu().numpy())[1:]


def summarize(c):
    record=metric(c)
    goal=[ZONE_CLASSES[i] for i in (1,2)]
    start=[ZONE_CLASSES[i] for i in (3,4)]
    record["goal_as_start_rate"]=float(c[np.ix_(goal,start)].sum()/max(1,c[goal,:].sum()))
    record["start_as_goal_rate"]=float(c[np.ix_(start,goal)].sum()/max(1,c[start,:].sum()))
    record["goal_start_same_side_swaps"]=int(sum(c[g,s]+c[s,g] for g,s in zip(goal,start,strict=True)))
    return record


@torch.no_grad()
def evaluate(model, root, rows, threshold, device, out=None):
    model.eval()
    confusion={name:np.zeros((8,8),np.int64) for name in ("baseline","refined")}
    samples={}
    palette=np.array([[35,36,38],[90,94,95],[62,82,245],[250,141,58],
                      [160,76,226],[243,206,64],[60,211,233],[102,125,138]])
    scenarios=("goal_A","goal_B","start_A","start_B")
    for begin in range(0,len(rows),8):
        subgroup=rows[begin:begin+8]
        _,coarse,_,central,_,zones=model(center.base.input_batch(root,subgroup).to(device))
        baseline=central_mask(coarse,central,threshold,(320,416))
        refined=zone_mask(baseline,zones)
        for row,before,after in zip(subgroup,baseline.cpu().numpy(),refined.cpu().numpy(),strict=True):
            true=center.base.read_image(root/row["regions"],grayscale=True)
            valid=true!=IGNORE_LABEL
            for key,pred in (("baseline",before),("refined",after)):
                codes=true[valid].astype(np.int64)*8+pred[valid]
                confusion[key]+=np.bincount(codes,minlength=64).reshape(8,8)
            if out is not None and row["scenario"] in scenarios and row["scenario"] not in samples:
                source=center.base.read_image(root/row["images"])
                panels=[source]
                for values in (true,before,after):
                    frame=source.copy()
                    shown=valid & np.isin(values,ZONE_CLASSES[1:])
                    frame[shown]=(.52*source[shown]+.48*palette[values[shown]]).astype(np.uint8)
                    panels.append(frame)
                samples[row["scenario"]]=np.hstack(panels)
    if samples:
        available=[key for key in scenarios if key in samples]
        canvas=np.full((47+322*len(available),416*4,3),29,np.uint8)
        for i,title in enumerate(("CAMERA","REFERENCE","BEFORE","REFINED")):
            cv2.putText(canvas,title,(12+i*416,30),0,.66,(242,247,252),2,cv2.LINE_AA)
        for i,key in enumerate(available):
            y=47+i*322
            canvas[y:y+320]=samples[key]
        if not cv2.imwrite(str(out/"得分区与起步区对照.png"),canvas):
            raise OSError("Could not write validation preview")
    return {k:{**summarize(v),"confusion":v.tolist()} for k,v in confusion.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","field","central","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--epochs",type=int,default=28)
    args=parser.parse_args()
    if args.epochs<1 or args.out.resolve().is_relative_to(center.base.REPO):
        parser.error("Use positive epochs and a new output directory outside the repository.")
    args.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    rng=torch.Generator().manual_seed(SEED)
    device=torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    yolo=center.base.REPO/"artifacts/real-yolo26/best.pt"
    digest=hashlib.sha256(yolo.read_bytes()).hexdigest()
    field=torch.load(args.field,map_location="cpu",weights_only=True)
    central=torch.load(args.central,map_location="cpu",weights_only=True)
    field_hash=hashlib.sha256(args.field.read_bytes()).hexdigest()
    assert digest==field["yolo_sha256"]==central["yolo_sha256"]
    assert field_hash==central["field_head_sha256"]
    model=FrozenFieldWithZones.from_checkpoint(yolo)
    model.field_head.load_state_dict(field["state_dict"])
    model.central_refiner.load_state_dict(central["state_dict"])
    rows=read_rows(args.data)
    x=center.base.input_batch(args.data,rows["val"][:3])
    with torch.no_grad():
        original=model.detector(x)[0].clone()
    model.to(device)
    caches={split:center.cache(model,args.data,rows[split],device,split,pack_mask=pack,
                                mask_channels=NUM_ZONES+1) for split in ("train","val")}
    frequency=caches["train"][3][:,:NUM_ZONES].float().sum(dim=(0,2,3))
    weights=(frequency.max()/frequency.clamp_min(1.)).pow(.30).clamp_max(2.6).to(device)
    optimizer=torch.optim.AdamW(model.zone_refiner.parameters(),lr=.0018,weight_decay=.0006)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=.00015)
    checkpoint=args.out/"zone_refiner.pt"
    best=-1.
    with (args.out/"epochs.jsonl").open("x",buffering=1) as trace:
        for epoch in range(1,args.epochs+1):
            model.train()
            order=torch.randperm(len(rows["train"]),generator=rng)
            loss_sum=0.
            for detail,coarse,color,target in center.base.batches(caches["train"],order,24,device):
                logits=model.zone_refiner(detail,coarse,color)
                loss=loss_fn(logits,target,weights)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_sum+=float(loss.detach())*len(logits)
            schedule.step()
            per_zone=validate(model.zone_refiner,caches["val"],device)
            objective=float(per_zone.mean())
            record=dict(epoch=epoch,loss=loss_sum/len(order),zone_miou=objective,
                        zone_iou=per_zone.tolist())
            trace.write(json.dumps(record)+"\n")
            print(record,flush=True)
            if objective>best:
                best=objective
                torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.zone_refiner.state_dict().items()},
                                yolo_sha256=digest,field_head_sha256=field_hash,epoch=epoch,
                                central_refiner_sha256=hashlib.sha256(args.central.read_bytes()).hexdigest(),
                                labels=[FIELD_CLASSES[i] for i in ZONE_CLASSES]),checkpoint)
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model.zone_refiner.load_state_dict(saved["state_dict"])
    result=evaluate(model,args.data,rows["val"],central["threshold"],device,args.out)
    model.cpu().eval()
    with torch.no_grad():
        assert torch.equal(original,model(x)[0][0])
    for module, ref in ((model.field_head,field),(model.central_refiner,central)):
        assert all(torch.equal(v,module.state_dict()[k]) for k,v in ref["state_dict"].items())
    assert digest==hashlib.sha256(yolo.read_bytes()).hexdigest()
    report=dict(epoch=saved["epoch"],epochs=args.epochs,train_images=len(rows["train"]),
                val_images=len(rows["val"]),detector_unchanged=True,field_unchanged=True,
                central_refiner_unchanged=True,metrics=result)
    (args.out/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    print("complete", args.out,flush=True)


if __name__=="__main__":
    main()

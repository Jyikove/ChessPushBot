"""Train the stride-4 central field refiner against the unchanged field model."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import train_field_head as base
from continue_central_field_head import read_rows, metric
from duelbot.modeling.field_labels import FIELD_CLASSES, IGNORE_LABEL
from duelbot.perception.central_refiner import CENTRAL, FrozenFieldWithRefiner, central_mask

SEED = 987124
HEIGHT, WIDTH = 80, 104
THRESHOLDS = (-.5, 0., .35, .7, 1.05, 1.4)


def pack(mask):
    center=(mask==CENTRAL).astype(np.uint8)
    floor=(mask==FIELD_CLASSES.index("floor")).astype(np.uint8)
    valid=mask!=IGNORE_LABEL
    across=cv2.dilate(center,np.ones((5,5),np.uint8)) & cv2.dilate(floor,np.ones((5,5),np.uint8))
    # An occluding chessman or the image edge is not a central field boundary.
    visible_contour=(across!=0) & valid
    def blocks(src):
        return src.reshape(HEIGHT,4,WIDTH,4)
    return np.stack((blocks(center).mean(axis=(1,3)), blocks(valid).mean(axis=(1,3)),
                     blocks(visible_contour).any(axis=(1,3))),axis=0)


@torch.no_grad()
def cache(model, root, rows, device, label, *, pack_mask=pack, mask_channels=3):
    n=len(rows)
    detail=torch.empty((n,64,HEIGHT,WIDTH),dtype=torch.float16)
    prior=torch.empty((n,len(FIELD_CLASSES),40,52),dtype=torch.float16)
    color=torch.empty((n,3,HEIGHT,WIDTH),dtype=torch.float16)
    masks=torch.empty((n,mask_channels,HEIGHT,WIDTH),dtype=torch.float16)
    layers=model.detector.model[:max(model.FEATURE_LAYERS)+1]
    if any(layer.f!=-1 for layer in layers):
        raise ValueError("YOLO feature prefix is no longer sequential")
    for begin in range(0,n,16):
        end=min(begin+16,n)
        images=base.input_batch(root,rows[begin:end]).to(device)
        value=images
        maps=[]
        for index,layer in enumerate(layers):
            value=layer(value)
            if index in model.FEATURE_LAYERS:
                maps.append(value)
            if index==model.central_refiner.FEATURE_LAYER:
                detail[begin:end].copy_(value.to(device="cpu",dtype=torch.float16))
        logits,_=model.field_head(*maps)
        prior[begin:end].copy_(logits.to(device="cpu",dtype=torch.float16))
        color[begin:end].copy_(F.avg_pool2d(images,4).to(device="cpu",dtype=torch.float16))
        for i,row in enumerate(rows[begin:end],begin):
            mask=base.read_image(root/row["regions"],grayscale=True)
            masks[i].copy_(torch.from_numpy(pack_mask(mask)))
        if end%384==0 or end==n:
            print("cache",label,end,n,flush=True)
    return detail,prior,color,masks


def loss_fn(logits, edge, packed):
    foreground,valid,contour=packed.unbind(1)
    target=foreground/valid.clamp_min(1e-6)
    pixel=F.binary_cross_entropy_with_logits(logits,target,reduction="none")
    bce=(pixel*valid).sum()/valid.sum().clamp_min(1.)
    probability=logits.sigmoid()*valid
    dice=(2*(probability*target).sum()+1.)/(probability.sum()+foreground.sum()+1.)
    aux=F.binary_cross_entropy_with_logits(edge,contour,reduction="none",pos_weight=edge.new_tensor(5.))
    aux=(aux*valid).sum()/valid.sum().clamp_min(1.)
    return bce+.65*(1-dice)+.22*aux


@torch.no_grad()
def grid_scores(head, dataset, device):
    totals=torch.zeros((len(THRESHOLDS),3),device=device)
    head.eval()
    for detail,coarse,color,target in base.batches(dataset,torch.arange(len(dataset[0])),24,device):
        logits,_=head(detail,coarse,color)
        foreground,valid,_=target.unbind(1)
        for j,threshold in enumerate(THRESHOLDS):
            decisions=central_mask(coarse,logits,threshold,(HEIGHT,WIDTH))
            pred=(decisions==CENTRAL).float()
            totals[j]+=torch.stack(((pred*foreground).sum(),(pred*valid).sum(),foreground.sum()))
    return [float(hit/max(1.,pred+real-hit)) for hit,pred,real in totals.cpu().tolist()]


@torch.no_grad()
def evaluate(model, root, rows, threshold, device, preview_dir=None):
    model.eval()
    result={"baseline":defaultdict(lambda:np.zeros((8,8),np.int64)),
            "refined":defaultdict(lambda:np.zeros((8,8),np.int64))}
    sample_cards={}
    for begin in range(0,len(rows),8):
        subset=rows[begin:begin+8]
        _,coarse,_,logits,_=model(base.input_batch(root,subset).to(device))
        original=F.interpolate(coarse,(320,416),mode="bilinear",align_corners=False).argmax(1).cpu().numpy()
        prediction=central_mask(coarse,logits,threshold,(320,416)).cpu().numpy()
        for row,old,new in zip(subset,original,prediction,strict=True):
            truth=base.read_image(root/row["regions"],grayscale=True)
            visible=truth!=IGNORE_LABEL
            for name,labels in (("baseline",old),("refined",new)):
                codes=8*truth[visible].astype(np.int64)+labels[visible]
                confusion=np.bincount(codes,minlength=64).reshape(8,8)
                result[name]["all"]+=confusion
                if "case" in row:
                    result[name][row["case"]]+=confusion
            case=row.get("case")
            if preview_dir is not None and case is not None and case not in sample_cards:
                raw=base.read_image(root/row["images"])
                views=[raw]
                for label in (truth,old,new):
                    img=raw.copy()
                    m=visible & (label==CENTRAL)
                    img[m]=(.55*img[m]+.45*np.array((55,220,255))).astype(np.uint8)
                    views.append(img)
                sample_cards[case]=np.hstack(views)
    if sample_cards:
        canvas=np.full((51+322*len(sample_cards),4*416,3),29,np.uint8)
        for i,name in enumerate(("CAMERA","REFERENCE","BEFORE","REFINED")):
            cv2.putText(canvas,name,(12+i*416,32),0,.72,(240,245,250),2,cv2.LINE_AA)
        for i,case in enumerate(("partial_line","pile_occlusion","glare")):
            if case in sample_cards:
                y=51+322*i
                canvas[y:y+320]=sample_cards[case]
                cv2.putText(canvas,case,(12,y+25),0,.55,(250,247,233),2,cv2.LINE_AA)
        assert cv2.imwrite(str(preview_dir/"中央区预测对照.png"),canvas)
    return {model_name:{k:metric(v) for k,v in groups.items()} for model_name,groups in result.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("original","hard","field","out"):
        p.add_argument(arg,type=Path)
    p.add_argument("--epochs",type=int,default=25)
    args=p.parse_args()
    if args.epochs<1 or args.out.resolve().is_relative_to(base.REPO):
        p.error("Use positive epochs and a new output directory outside the repository")
    args.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    device=torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    yolo=base.REPO/"artifacts/real-yolo26/best.pt"
    digest=hashlib.sha256(yolo.read_bytes()).hexdigest()
    state=torch.load(args.field,weights_only=True,map_location="cpu")
    assert state["yolo_sha256"]==digest
    model=FrozenFieldWithRefiner.from_checkpoint(yolo)
    model.field_head.load_state_dict(state["state_dict"])
    originals=read_rows(args.original)
    hard=read_rows(args.hard)
    example=base.input_batch(args.original,originals["val"][:3])
    detector_state={k:p.clone() for k,p in model.detector.state_dict().items()}
    with torch.no_grad():
        original=model.detector(example)[0].clone()
    model.to(device)
    original_train=cache(model,args.original,originals["train"],device,"original train")
    hard_train=cache(model,args.hard,hard["train"],device,"hard train")
    original_val=cache(model,args.original,originals["val"],device,"original val")
    hard_val=cache(model,args.hard,hard["val"],device,"hard val")
    rng=torch.Generator().manual_seed(SEED)
    optimizer=torch.optim.AdamW(model.central_refiner.parameters(),lr=.002,weight_decay=.0006)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=.00015)
    best=-1.
    checkpoint=args.out/"central_refiner.pt"
    with (args.out/"epochs.jsonl").open("x",buffering=1) as stream:
        for epoch in range(1,args.epochs+1):
            model.train()
            old=torch.randperm(len(original_train[0]),generator=rng)[:960]
            new=torch.randperm(len(hard_train[0]),generator=rng)[:480]
            loaders=(base.batches(original_train,old,24,device),base.batches(hard_train,new,24,device))
            accum=0.
            for step in range(60):
                detail,coarse,color,target=next(loaders[step%3==2])
                logits,edge=model.central_refiner(detail,coarse,color)
                loss=loss_fn(logits,edge,target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                accum+=float(loss.detach())
            schedule.step()
            old_scores=grid_scores(model.central_refiner,original_val,device)
            hard_scores=grid_scores(model.central_refiner,hard_val,device)
            at=int(np.argmax(old_scores))
            row=dict(epoch=epoch,loss=accum/60,threshold=THRESHOLDS[at],
                     old_central_iou=old_scores[at],hard_central_iou=hard_scores[at])
            stream.write(json.dumps(row)+"\n")
            print(row,flush=True)
            if old_scores[at]>best:
                best=old_scores[at]
                torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.central_refiner.state_dict().items()},
                                field_head_sha256=hashlib.sha256(args.field.read_bytes()).hexdigest(),
                                yolo_sha256=digest,epoch=epoch,threshold=THRESHOLDS[at]),checkpoint)
    fitted=torch.load(checkpoint,weights_only=True,map_location="cpu")
    model.central_refiner.load_state_dict(fitted["state_dict"])
    final=dict(epoch=fitted["epoch"],threshold=fitted["threshold"],original=evaluate(
        model,args.original,originals["val"],fitted["threshold"],device),hard=evaluate(
        model,args.hard,hard["val"],fitted["threshold"],device,args.out))
    model.cpu().eval()
    with torch.no_grad():
        assert torch.equal(original,model(example)[0][0])
    assert all(torch.equal(v,model.detector.state_dict()[k]) for k,v in detector_state.items())
    assert all(torch.equal(v,model.field_head.state_dict()[k]) for k,v in state["state_dict"].items())
    assert hashlib.sha256(yolo.read_bytes()).hexdigest()==digest
    final.update(detector_unchanged=True,base_field_unchanged=True,device=str(device),seed=SEED,
                 original_data=str(args.original),hard_data=str(args.hard),base_field_checkpoint=str(args.field))
    (args.out/"comparison.json").write_text(json.dumps(final,indent=2)+"\n")
    print("complete",args.out,flush=True)


if __name__=="__main__":
    main()

"""Continue a frozen-YOLO field head with and without the new hard scenes."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import train_field_head as train
from duelbot.perception.field_head import ContextFieldHead
from duelbot.modeling.field_labels import FIELD_CLASSES, IGNORE_LABEL

CENTRAL = FIELD_CLASSES.index("central_placement")
SEED = 629191
BATCH = 32
SAMPLES_PER_EPOCH = 1600
HARD_PER_EPOCH = 448


def read_rows(root):
    rows=[json.loads(line) for line in (root/"samples.jsonl").read_text().splitlines()]
    return {name:sorted((r for r in rows if r["split"]==name),key=lambda r:r["index"])
            for name in ("train","val")}


@torch.no_grad()
def coarse(head, cache, device):
    head.eval()
    n=len(cache[0])
    confusion=torch.zeros((train.CLASSES,train.CLASSES),device=device)
    for s8,s16,masks,_ in train.batches(cache,torch.arange(n),BATCH,device):
        logits,_=head(s8,s16)
        prediction=F.one_hot(logits.argmax(1),train.CLASSES).float().reshape(-1,train.CLASSES)
        confusion+=masks.permute(0,2,3,1).reshape(-1,train.CLASSES).T@prediction
    scores=train.ious(confusion.cpu().numpy())
    return float(scores[CENTRAL]),float(scores.mean())


def continue_fit(head, initial, cache, old_val, hard_val, weights, epochs,
                 device, out, tag, include_hard, detector_digest):
    head.load_state_dict(initial)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.0012,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs,eta_min=.00012)
    rng=torch.Generator().manual_seed(SEED)
    reference_len=1600
    best=-1.
    record=None
    with (out/f"{tag}_epochs.jsonl").open("x",buffering=1) as trace:
        for epoch in range(1,epochs+1):
            head.train()
            old=torch.randperm(reference_len,generator=rng)
            if include_hard:
                new=reference_len+torch.randperm(len(cache[0])-reference_len,generator=rng)[:HARD_PER_EPOCH]
                order=torch.cat((old[:SAMPLES_PER_EPOCH-HARD_PER_EPOCH],new))
                order=order[torch.randperm(len(order),generator=rng)]
            else:
                order=old
            loss_sum=0.
            for s8,s16,regions,seam in train.batches(cache,order,BATCH,device):
                logits,seam_logits=head(s8,s16)
                loss=train.loss_fn(logits,seam_logits,regions,seam,weights)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_sum+=float(loss.detach())*len(s8)
            scheduler.step()
            central_old,miou_old=coarse(head,old_val,device)
            central_hard,miou_hard=coarse(head,hard_val,device)
            metrics=dict(epoch=epoch,loss=loss_sum/len(order),old_central_iou=central_old,
                         hard_central_iou=central_hard,old_miou=miou_old,hard_miou=miou_hard)
            trace.write(json.dumps(metrics)+"\n")
            # Keep model selection on the original validation split. The new
            # hard split is still reported separately, without selecting on it.
            selection=central_old+.35*miou_old
            if selection>best:
                best=selection
                record=metrics
                torch.save(dict(state_dict={k:v.detach().cpu() for k,v in head.state_dict().items()},
                                epoch=epoch,yolo_sha256=detector_digest,
                                labels=FIELD_CLASSES,feature_layers=train.FrozenYoloField.FEATURE_LAYERS),
                           out/f"{tag}.pt")
            if epoch%5==0 or epoch==1:
                print(tag,metrics,flush=True)
    return record


def metric(c):
    values=train.ious(c)
    true_positive=c[CENTRAL,CENTRAL]
    return dict(miou=float(values.mean()),central_iou=float(values[CENTRAL]),
                central_precision=float(true_positive/max(1,c[:,CENTRAL].sum())),
                central_recall=float(true_positive/max(1,c[CENTRAL,:].sum())),
                iou_by_class=dict(zip(FIELD_CLASSES,values.tolist(),strict=True)))


@torch.no_grad()
def evaluate(model,root,rows,device):
    model.eval()
    confusion={}
    for offset in range(0,len(rows),8):
        chunk=rows[offset:offset+8]
        _,logits,_=model(train.input_batch(root,chunk).to(device))
        decisions=F.interpolate(logits,(320,416),mode="bilinear",align_corners=False).argmax(1).cpu().numpy()
        for row,predicted in zip(chunk,decisions,strict=True):
            mask=train.read_image(root/row["regions"],grayscale=True)
            valid=mask!=IGNORE_LABEL
            pixels=train.CLASSES*mask[valid].astype(np.int64)+predicted[valid]
            c=np.bincount(pixels,minlength=train.CLASSES**2).reshape(train.CLASSES,train.CLASSES)
            for key in ("all",row.get("case")):
                if key is not None:
                    confusion.setdefault(key,np.zeros_like(c))
                    confusion[key]+=c
    return {group:metric(c) for group,c in confusion.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("hard",type=Path)
    p.add_argument("initial_head",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--epochs",type=int,default=30)
    a=p.parse_args()
    if a.epochs<1 or a.out.resolve().is_relative_to(train.REPO):
        p.error("Use positive epochs and a new output directory outside the repository")
    a.out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device=torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt=train.REPO/"artifacts/real-yolo26/best.pt"
    initial_digest=hashlib.sha256(ckpt.read_bytes()).hexdigest()
    saved=torch.load(a.initial_head,map_location="cpu",weights_only=True)
    assert saved["yolo_sha256"]==initial_digest
    initial=saved["state_dict"]
    model=train.FrozenYoloField.from_checkpoint(ckpt).eval()
    model.field_head=ContextFieldHead().eval()
    detector_state={name:value.clone() for name,value in model.detector.state_dict().items()}
    original,hard=read_rows(a.original),read_rows(a.hard)
    assert len(original["train"])==1600 and len(hard["train"])>=HARD_PER_EPOCH
    sample=train.input_batch(a.original,original["val"][:3])
    with torch.no_grad():
        reference=model.detector(sample)[0].clone()
    model.to(device)
    original_train=train.cache_features(model.detector,a.original,original["train"],16,device,"old train")
    hard_train=train.cache_features(model.detector,a.hard,hard["train"],16,device,"hard train")
    old_val=train.cache_features(model.detector,a.original,original["val"],16,device,"old val")
    hard_val=train.cache_features(model.detector,a.hard,hard["val"],16,device,"hard val")
    freq=original_train[2].sum(dim=(0,2,3))
    weights=(freq.max()/freq.clamp_min(1.)).pow(.35).clamp_max(4.).to(device)
    mixed=tuple(torch.cat((x,y)) for x,y in zip(original_train,hard_train,strict=True))
    del original_train,hard_train
    model.field_head.load_state_dict(initial)
    started=time.monotonic()
    result=dict(seed=SEED,device=str(device),epochs=a.epochs,steps_per_epoch=SAMPLES_PER_EPOCH//BATCH,
                hard_samples_per_mixed_epoch=HARD_PER_EPOCH,input_head=str(a.initial_head),
                detector_sha256=initial_digest,original_data=str(a.original),hard_data=str(a.hard),
                trials={"initial":dict(original=evaluate(model,a.original,original["val"],device),
                                       hard=evaluate(model,a.hard,hard["val"],device))})
    for tag,add in (("control_original_only",False),("central_hard_head",True)):
        best=continue_fit(model.field_head,initial,mixed,old_val,hard_val,weights,a.epochs,
                          device,a.out,tag,add,initial_digest)
        model.field_head.load_state_dict(torch.load(a.out/f"{tag}.pt",weights_only=True)["state_dict"])
        result["trials"][tag]=dict(selected=best,original=evaluate(model,a.original,original["val"],device),
                                   hard=evaluate(model,a.hard,hard["val"],device))
        (a.out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    model.cpu().eval()
    with torch.no_grad():
        assert torch.equal(reference,model(sample)[0][0])
    assert all(torch.equal(value,model.detector.state_dict()[name]) for name,value in detector_state.items())
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest()==initial_digest
    result.update(detector_unchanged=True,wall_time_s=time.monotonic()-started)
    (a.out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print("complete",a.out,flush=True)


if __name__=="__main__":
    main()

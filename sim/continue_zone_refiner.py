"""Measure the benefit of new goal/starting-strip boundary samples."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import train_zone_refiner as zones
from duelbot.perception.zone_refiner import FrozenFieldWithZones

SEED=431208
STEPS=64
BATCH=24
NEW_PER_EPOCH=384
PER_EPOCH=STEPS*BATCH


def pack(mask):
    original=zones.pack(mask)
    floor=(mask==1).astype(np.uint8)
    strip=np.isin(mask,(4,5)).astype(np.uint8)
    kernel=np.ones((9,9),np.uint8)
    boundary=cv2.dilate(floor,kernel)&cv2.dilate(strip,kernel)&(mask!=255)
    strip_edge=boundary.reshape(80,4,104,4).mean(axis=(1,3))
    original[-1]=np.maximum(original[-1],strip_edge)
    return original


def source_batches(original,new,additional,rng,device):
    old_n,new_n=len(original[0]),len(new[0])
    n_old=PER_EPOCH-(NEW_PER_EPOCH if additional else 0)
    old_ids=torch.randperm(old_n,generator=rng)[:n_old]
    if len(old_ids)!=n_old:
        raise ValueError("Original training data is smaller than the epoch budget")
    if not additional:
        yield from zones.center.base.batches(original,old_ids,BATCH,device)
        return
    new_ids=torch.randperm(new_n,generator=rng)[:NEW_PER_EPOCH]
    if len(new_ids)!=NEW_PER_EPOCH:
        raise ValueError("New boundary training data is smaller than the epoch budget")
    sources=torch.randperm(STEPS,generator=rng)<(NEW_PER_EPOCH//BATCH)
    old_batches=zones.center.base.batches(original,old_ids,BATCH,device)
    new_batches=zones.center.base.batches(new,new_ids,BATCH,device)
    for use_new in sources.tolist():
        yield next(new_batches if use_new else old_batches)


def fit(model,checkpoint,original,hard,val,weights,epochs,device,out,tag,additional):
    head=model.zone_refiner
    head.load_state_dict(checkpoint["state_dict"])
    optimizer=torch.optim.AdamW(head.parameters(),lr=.0008,weight_decay=.0006)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs,eta_min=.00010)
    rng=torch.Generator().manual_seed(SEED)
    best=-1.
    target=out/f"{tag}.pt"
    with (out/f"{tag}_epochs.jsonl").open("x",buffering=1) as trace:
        for epoch in range(1,epochs+1):
            model.train()
            loss_sum=0.
            for detail,coarse,color,packed in source_batches(original,hard,additional,rng,device):
                logits=head(detail,coarse,color)
                loss=zones.loss_fn(logits,packed,weights)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_sum+=float(loss.detach())
            scheduler.step()
            per_zone=zones.validate(head,val,device)
            objective=float(per_zone.mean())
            row=dict(epoch=epoch,loss=loss_sum/STEPS,zone_iou=per_zone.tolist(),zone_average=objective)
            trace.write(json.dumps(row)+"\n")
            print(tag,row,flush=True)
            if objective>best:
                best=objective
                saved=dict(checkpoint,epoch=epoch,state_dict={k:v.detach().cpu() for k,v in head.state_dict().items()})
                torch.save(saved,target)
    return torch.load(target,weights_only=True,map_location="cpu")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("original","hard","field","central","zones","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--epochs",type=int,default=19)
    a=parser.parse_args()
    repo=zones.center.base.REPO
    if a.epochs<1 or a.out.resolve().is_relative_to(repo):
        parser.error("Use positive epochs and a new output directory outside the repository.")
    a.out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device=torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    yolo=repo/"artifacts/real-yolo26/best.pt"
    digest=hashlib.sha256(yolo.read_bytes()).hexdigest()
    field,center,baseline=[torch.load(path,weights_only=True,map_location="cpu") for path in (a.field,a.central,a.zones)]
    assert all(state["yolo_sha256"]==digest for state in (field,center,baseline))
    assert hashlib.sha256(a.field.read_bytes()).hexdigest()==baseline["field_head_sha256"]
    assert hashlib.sha256(a.central.read_bytes()).hexdigest()==baseline["central_refiner_sha256"]
    model=FrozenFieldWithZones.from_checkpoint(yolo)
    model.field_head.load_state_dict(field["state_dict"])
    model.central_refiner.load_state_dict(center["state_dict"])
    state={k:v.clone() for k,v in model.detector.state_dict().items()}
    old,hard=zones.read_rows(a.original),zones.read_rows(a.hard)
    example=zones.center.base.input_batch(a.original,old["val"][:3])
    with torch.no_grad():
        reference=model.detector(example)[0].clone()
    model.to(device)
    cache=zones.center.cache
    opts=dict(pack_mask=pack,mask_channels=zones.NUM_ZONES+1)
    old_train=cache(model,a.original,old["train"],device,"original train",**opts)
    hard_train=cache(model,a.hard,hard["train"],device,"boundary train",**opts)
    old_val=cache(model,a.original,old["val"],device,"original val",**opts)
    frequencies=old_train[3][:,:zones.NUM_ZONES].float().sum((0,2,3))
    weights=(frequencies.max()/frequencies.clamp_min(1.)).pow(.30).clamp_max(2.6).to(device)
    result=dict(seed=SEED,epochs=a.epochs,steps_per_epoch=STEPS,new_per_epoch=NEW_PER_EPOCH,
                original_data=str(a.original),boundary_data=str(a.hard),metrics={})
    for tag,trial in (("baseline",None),("continuation_control",False),("boundary_head",True)):
        fit_state=baseline if trial is None else fit(model,baseline,old_train,hard_train,old_val,
                                                     weights,a.epochs,device,a.out,tag,trial)
        model.zone_refiner.load_state_dict(fit_state["state_dict"])
        original=zones.evaluate(model,a.original,old["val"],center["threshold"],device,
                                a.out if trial else None)["refined"]
        difficult=zones.evaluate(model,a.hard,hard["val"],center["threshold"],device)["refined"]
        scenarios={}
        for case in sorted({r["case"] for r in hard["val"]}):
            group=[r for r in hard["val"] if r["case"]==case]
            scenarios[case]=zones.evaluate(model,a.hard,group,center["threshold"],device)["refined"]
        result["metrics"][tag]=dict(epoch=fit_state["epoch"],original=original,hard=difficult,scenarios=scenarios)
        (a.out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
        print("validated",tag,flush=True)
    model.cpu().eval()
    with torch.no_grad():
        assert torch.equal(reference,model(example)[0][0])
    assert all(torch.equal(v,model.detector.state_dict()[k]) for k,v in state.items())
    assert all(torch.equal(v,model.field_head.state_dict()[k]) for k,v in field["state_dict"].items())
    assert all(torch.equal(v,model.central_refiner.state_dict()[k]) for k,v in center["state_dict"].items())
    assert digest==hashlib.sha256(yolo.read_bytes()).hexdigest()
    result.update(detector_unchanged=True,field_unchanged=True,central_unchanged=True)
    (a.out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print("complete",a.out,flush=True)


if __name__=="__main__":
    main()

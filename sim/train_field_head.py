"""Train only the field head on saved MuJoCo images and masks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from duelbot.modeling.field_labels import FIELD_CLASSES, IGNORE_LABEL
from duelbot.perception.field_head import FrozenYoloField

CLASSES = len(FIELD_CLASSES)
H, W = 40, 52
STRIDE = 8


def read_image(path, grayscale=False):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (H*STRIDE, W*STRIDE):
        raise ValueError(f"Invalid input image: {path}")
    return image


def packed_labels(regions, seam):
    per_class = np.stack([regions == i for i in range(CLASSES)])
    populations = per_class.reshape(CLASSES, H, STRIDE, W, STRIDE).sum(axis=(2, 4))
    seam_positive = (seam == 1).reshape(H, STRIDE, W, STRIDE).any(axis=(1, 3))
    seam_valid = (seam != IGNORE_LABEL).reshape(H, STRIDE, W, STRIDE).any(axis=(1, 3))
    return populations.astype(np.float32) / STRIDE**2, np.stack((seam_positive, seam_valid))


def input_batch(root, rows):
    bgr = [read_image(root / row["images"]) for row in rows]
    array = np.ascontiguousarray(np.stack(bgr)[:, :, :, ::-1].transpose(0, 3, 1, 2))
    return torch.from_numpy(array).float() / 255.


@torch.no_grad()
def cache_features(detector, root, rows, batch_size, device, split):
    n = len(rows)
    stride8 = torch.empty((n, 128, H, W), dtype=torch.float16)
    stride16 = torch.empty((n, 128, H//2, W//2), dtype=torch.float16)
    regions = torch.empty((n, CLASSES, H, W))
    seam = torch.empty((n, 2, H, W), dtype=torch.bool)
    stop_layer = FrozenYoloField.FEATURE_LAYERS[-1]
    layers = detector.model[:stop_layer+1]
    if any(layer.f != -1 for layer in layers):
        raise ValueError("YOLO feature route differs from the frozen sequential prefix")
    for begin in range(0, n, batch_size):
        end = min(begin + batch_size, n)
        batch = rows[begin:end]
        value = input_batch(root, batch).to(device)
        for i, layer in enumerate(layers):
            value = layer(value)
            if i == FrozenYoloField.FEATURE_LAYERS[0]:
                stride8[begin:end].copy_(value.to(device="cpu", dtype=torch.float16))
        stride16[begin:end].copy_(value.to(device="cpu", dtype=torch.float16))
        for j, row in enumerate(batch, begin):
            region = read_image(root / row["regions"], grayscale=True)
            line = read_image(root / row["seam"], grayscale=True)
            r, s = packed_labels(region, line)
            regions[j].copy_(torch.from_numpy(r))
            seam[j].copy_(torch.from_numpy(s))
        if end % 256 == 0 or end == n:
            print(f"cache {split} {end}/{n}", flush=True)
    return stride8, stride16, regions, seam


def batches(cache, order, size, device):
    for start in range(0, len(order), size):
        indexes = order[start:start+size]
        yield tuple(value[indexes].to(device=device, dtype=torch.float32) for value in cache)


def loss_fn(regions, seam, region_mask, seam_mask, weights):
    weighted = region_mask * weights[None, :, None, None]
    region_loss = -(weighted * regions.log_softmax(dim=1)).sum() / weighted.sum().clamp_min(1.)
    positive, valid = seam_mask.unbind(dim=1)
    logit = seam[:, 0]
    bce = F.binary_cross_entropy_with_logits(logit, positive, reduction="none")
    seam_loss = (bce * valid * (1. + 2.*positive)).sum() / valid.sum().clamp_min(1.)
    return region_loss + .75 * seam_loss


def ious(confusion):
    diagonal = confusion.diagonal()
    union = confusion.sum(axis=0) + confusion.sum(axis=1) - diagonal
    return np.divide(diagonal, union, where=union > 0, out=np.zeros_like(diagonal,dtype=float))


@torch.no_grad()
def validate_coarse(head, cache, batch_size, device, weights):
    head.eval()
    confusion = torch.zeros((CLASSES,CLASSES), device=device)
    seam_totals = torch.zeros((3,), device=device)
    total_loss = 0.
    n = len(cache[0])
    for s8,s16,regions,seam in batches(cache, torch.arange(n), batch_size, device):
        mask_logits, seam_logits = head(s8, s16)
        total_loss += float(loss_fn(mask_logits,seam_logits,regions,seam,weights))*len(s8)
        predicted = F.one_hot(mask_logits.argmax(dim=1),CLASSES).float().reshape(-1,CLASSES)
        truth = regions.permute(0,2,3,1).reshape(-1,CLASSES)
        confusion += truth.T @ predicted
        prediction = (seam_logits[:,0] >= 0.).float()*seam[:,1]
        seam_totals += torch.stack(((prediction*seam[:,0]).sum(), prediction.sum(), seam[:,0].sum()))
    c = confusion.cpu().numpy()
    seam_hit, seam_pred, seam_true = seam_totals.cpu().tolist()
    return dict(val_loss=total_loss/n, val_miou_coarse=float(ious(c).mean()),
                val_seam_f1_coarse=2*seam_hit/max(1.,seam_pred+seam_true))


@torch.no_grad()
def validate_full(model, root, rows, output, device):
    model.eval()
    confusion = np.zeros((CLASSES,CLASSES), dtype=np.int64)
    hits_pred = hits_true = predicted_count = true_count = 0
    selected = {}
    palette = np.array([[75,80,85],[78,159,88],[91,69,244],[247,126,52],
                        [220,76,186],[194,198,42],[56,192,239],[157,132,112]])
    sample_types = ("goal_A","goal_B","start_A","start_B","pieces","boundary")
    for begin in range(0,len(rows),8):
        batch = rows[begin:begin+8]
        _, regions, seam = model(input_batch(root,batch).to(device))
        shape = (H*STRIDE,W*STRIDE)
        predictions = F.interpolate(regions,shape,mode="bilinear",align_corners=False).argmax(1).cpu().numpy()
        lines = (F.interpolate(seam,shape,mode="bilinear",align_corners=False)[:,0] >= 0).cpu().numpy()
        for row,pred,line in zip(batch,predictions,lines,strict=True):
            truth = read_image(root/row["regions"], grayscale=True)
            seam_truth = read_image(root/row["seam"], grayscale=True)
            mask = truth != IGNORE_LABEL
            confusion += np.bincount(CLASSES*truth[mask].astype(np.int64)+pred[mask],
                                     minlength=CLASSES**2).reshape(CLASSES,CLASSES)
            active = seam_truth != IGNORE_LABEL
            target = seam_truth == 1
            line &= active
            wide_line = cv2.dilate(line.astype(np.uint8), np.ones((9,9),np.uint8)) > 0
            wide_target = cv2.dilate(target.astype(np.uint8), np.ones((9,9),np.uint8)) > 0
            hits_pred += int((line&wide_target).sum())
            hits_true += int((target&wide_line).sum())
            predicted_count += int(line.sum())
            true_count += int(target.sum())
            key = row["scenario"]
            if key in sample_types and key not in selected:
                image = read_image(root/row["images"])
                overlays = []
                for labels, edge in ((truth, target),(pred,line)):
                    out = image.copy()
                    foreground = mask & (labels < CLASSES)
                    out[foreground] = (.58*image[foreground]+.42*palette[labels[foreground]]).astype(np.uint8)
                    out[edge] = (50,250,255)
                    overlays.append(out)
                selected[key] = np.hstack((image,*overlays))

    preview = np.full((47+len(sample_types)*322,1248,3),28,dtype=np.uint8)
    for i,title in enumerate(("CAMERA","GROUND TRUTH","HEAD PREDICTION")):
        cv2.putText(preview,title,(14+416*i,30),0,.68,(238,245,250),2,cv2.LINE_AA)
    for i,key in enumerate(sample_types):
        top=47+322*i
        preview[top:top+320] = selected[key]
    if not cv2.imwrite(str(output/"验证集预测.png"),preview):
        raise OSError("Could not save validation preview")
    precision = hits_pred/max(1,predicted_count)
    recall = hits_true/max(1,true_count)
    return dict(miou=float(ious(confusion).mean()),
                iou_by_class=dict(zip(FIELD_CLASSES,ious(confusion).tolist(),strict=True)),
                seam_precision_within_4px=precision, seam_recall_within_4px=recall,
                seam_f1_within_4px=2*precision*recall/max(1e-12,precision+recall),
                confusion=confusion.tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--checkpoint",type=Path,default=REPO/"artifacts/real-yolo26/best.pt")
    parser.add_argument("--epochs",type=int,default=36)
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--features-batch",type=int,default=16)
    parser.add_argument("--device",default="mps" if torch.backends.mps.is_available() else "cpu")
    args=parser.parse_args()
    if min(args.epochs,args.batch,args.features_batch) < 1 or args.out.resolve().is_relative_to(REPO):
        parser.error("Use positive training sizes and a new output directory outside the repo.")
    args.out.mkdir(parents=True,exist_ok=False)
    device=torch.device(args.device)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(4569)
    rng=torch.Generator().manual_seed(4569)
    dataset=json.loads((args.data/"dataset.json").read_text())
    assert tuple(dataset["labels"]) == FIELD_CLASSES and dataset["ignore"] == IGNORE_LABEL
    items=[json.loads(s) for s in (args.data/"samples.jsonl").read_text().splitlines()]
    rows={split:sorted((r for r in items if r["split"]==split),key=lambda r:r["index"]) for split in ("train","val")}
    digest=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    net=FrozenYoloField.from_checkpoint(args.checkpoint)
    state_before={k:v.clone() for k,v in net.detector.state_dict().items()}
    x=input_batch(args.data,rows["val"][:3])
    with torch.no_grad():
        yolo_before=net.detector(x)[0].clone()
    net.to(device)
    training={name:cache_features(net.detector,args.data,rows[name],args.features_batch,device,name)
              for name in ("train","val")}
    class_freq = training["train"][2].sum(dim=(0,2,3))
    class_weights=(class_freq.max()/class_freq.clamp_min(1.)).pow(.35).clamp_max(4.)
    weights=class_weights.to(device)
    optimizer=torch.optim.AdamW(net.field_head.parameters(),lr=.004,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=.00025)
    best=-1.
    best_epoch=0
    start=time.monotonic()
    with (args.out/"epochs.jsonl").open("x",buffering=1) as history:
        for epoch in range(1,args.epochs+1):
            net.train()
            total=0.
            order=torch.randperm(len(rows["train"]),generator=rng)
            for s8,s16,regions,seam in batches(training["train"],order,args.batch,device):
                logits,seam_logits=net.field_head(s8,s16)
                loss=loss_fn(logits,seam_logits,regions,seam,weights)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += float(loss.detach())*len(s8)
            scheduler.step()
            record=dict(epoch=epoch,train_loss=total/len(order),
                        **validate_coarse(net.field_head,training["val"],args.batch,device,weights))
            history.write(json.dumps(record,allow_nan=False)+"\n")
            print(f"epoch {epoch:02d}/{args.epochs} loss {record['train_loss']:.4f} "
                  f"val mIoU {record['val_miou_coarse']:.1%} seam F1 {record['val_seam_f1_coarse']:.1%}",flush=True)
            if record["val_miou_coarse"] > best:
                best=record["val_miou_coarse"]
                best_epoch=epoch
                torch.save(dict(state_dict=net.field_head.state_dict(),epoch=epoch,yolo_sha256=digest,
                                labels=FIELD_CLASSES,feature_layers=net.FEATURE_LAYERS),args.out/"field_head.pt")
    saved=torch.load(args.out/"field_head.pt",map_location="cpu",weights_only=True)
    net.field_head.load_state_dict(saved["state_dict"])
    results=validate_full(net,args.data,rows["val"],args.out,device)
    net.cpu().eval()
    with torch.no_grad():
        assert torch.equal(yolo_before,net(x)[0][0])
    assert all(torch.equal(before,net.detector.state_dict()[name]) for name,before in state_before.items())
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()==digest
    results.update(best_epoch=best_epoch, epochs=args.epochs,device=args.device,seed=4569,
                   train_images=len(rows["train"]),val_images=len(rows["val"]),yolo_frozen_exact=True,
                   yolo_checkpoint=str(args.checkpoint),yolo_sha256=digest,torch_version=torch.__version__,
                   data_path=str(args.data),class_weights=class_weights.tolist(),
                   train_wall_s=time.monotonic()-start)
    (args.out/"result.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(json.dumps(results,indent=2),flush=True)


if __name__=="__main__":
    main()

"""Train only the field head on saved MuJoCo images and masks."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[1]
from duelbot.modeling.field_labels import FIELD_CLASSES, IGNORE_LABEL, LITE_FIELD_CLASSES
from duelbot.perception.field_head import FIELD_HEADS, FrozenYoloField

CLASSES = len(FIELD_CLASSES)
H, W = 40, 52
STRIDE = 8


def read_image(path, grayscale=False):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (H*STRIDE, W*STRIDE):
        raise ValueError(f"Invalid input image: {path}")
    return image


def packed_labels(regions, seam, classes=CLASSES):
    per_class = np.stack([regions == i for i in range(classes)])
    populations = per_class.reshape(classes, H, STRIDE, W, STRIDE).sum(axis=(2, 4))
    seam_positive = (seam == 1).reshape(H, STRIDE, W, STRIDE).any(axis=(1, 3))
    seam_valid = (seam != IGNORE_LABEL).reshape(H, STRIDE, W, STRIDE).any(axis=(1, 3))
    return populations.astype(np.float32) / STRIDE**2, np.stack((seam_positive, seam_valid))


def input_batch(root, rows):
    bgr = [read_image(root / row["images"]) for row in rows]
    array = np.ascontiguousarray(np.stack(bgr)[:, :, :, ::-1].transpose(0, 3, 1, 2))
    return torch.from_numpy(array).float() / 255.


@torch.no_grad()
def cache_features(detector, root, rows, batch_size, device, split, classes=CLASSES, *,
                   pooled_rgb=False, feature_layers=FrozenYoloField.FEATURE_LAYERS, paint_targets=False):
    n = len(rows)
    features = {}
    rgb = torch.empty((n, 3, H, W), dtype=torch.float16) if pooled_rgb else None
    regions = torch.zeros((n, classes + (2 if paint_targets else 0), H, W))
    seam = torch.empty((n, 2, H, W), dtype=torch.bool)
    stop_layer = feature_layers[-1]
    layers = detector.model[:stop_layer+1]
    if any(layer.f != -1 for layer in layers):
        raise ValueError("YOLO feature route differs from the frozen sequential prefix")
    for begin in range(0, n, batch_size):
        end = min(begin + batch_size, n)
        batch = rows[begin:end]
        value = input_batch(root, batch).to(device)
        if rgb is not None:
            rgb[begin:end].copy_(F.avg_pool2d(value, STRIDE, stride=STRIDE).to("cpu"))
        for i, layer in enumerate(layers):
            value = layer(value)
            if i in feature_layers:
                if i not in features:
                    features[i] = torch.empty((n, *value.shape[1:]), dtype=torch.float16)
                features[i][begin:end].copy_(value.to(device="cpu", dtype=torch.float16))
        for j, row in enumerate(batch, begin):
            region = read_image(root / row["regions"], grayscale=True)
            line = read_image(root / row["seam"], grayscale=True)
            r, s = packed_labels(region, line, classes)
            regions[j, :classes].copy_(torch.from_numpy(r))
            if paint_targets and row.get("domain") == "sim":
                source = Path(row["source_image"])
                original = read_image(source.parent.parent / "regions" / source.with_suffix(".png").name, True)
                color = np.stack([original == FIELD_CLASSES.index(name) for name in ("red_goal", "blue_goal")])
                if not np.array_equal(color.any(axis=0), region == LITE_FIELD_CLASSES.index("goal")):
                    raise ValueError(f"Paint labels disagree with original geometry: {source}")
                coverage = color.reshape(2, H, STRIDE, W, STRIDE).mean(axis=(2, 4))
                regions[j, classes:].copy_(torch.from_numpy(coverage))
            seam[j].copy_(torch.from_numpy(s))
        if end % 256 == 0 or end == n:
            print(f"cache {split} {end}/{n}", flush=True)
    tensors = tuple(features[i] for i in feature_layers)
    if rgb is not None:
        tensors += (rgb,)
    return *tensors, regions, seam


def batches(cache, order, size, device):
    for start in range(0, len(order), size):
        indexes = order[start:start+size]
        yield tuple(value[indexes].to(device=device, dtype=torch.float32) for value in cache)


def loss_fn(regions, seam, region_mask, seam_mask, weights, goal_dice=0.):
    weighted = region_mask * weights[None, :, None, None]
    region_loss = -(weighted * regions.log_softmax(dim=1)).sum() / weighted.sum().clamp_min(1.)
    positive, valid = seam_mask.unbind(dim=1)
    logit = seam[:, 0]
    bce = F.binary_cross_entropy_with_logits(logit, positive, reduction="none")
    seam_loss = (bce * valid * (1. + 2.*positive)).sum() / valid.sum().clamp_min(1.)
    loss = region_loss + .75 * seam_loss
    if goal_dice:
        goal = LITE_FIELD_CLASSES.index("goal")
        target = region_mask[:, goal]
        support = region_mask.sum(dim=1)
        prediction = regions.softmax(dim=1)[:, goal]
        intersection = (prediction * target).sum()
        dice = (2*intersection + 1.) / ((prediction * support).sum() + target.sum() + 1.)
        loss = loss + goal_dice * (1. - dice)
    return loss


def ious(confusion):
    diagonal = confusion.diagonal()
    union = confusion.sum(axis=0) + confusion.sum(axis=1) - diagonal
    return np.divide(diagonal, union, where=union > 0, out=np.zeros_like(diagonal,dtype=float))


@torch.no_grad()
def validate_coarse(head, cache, batch_size, device, weights, order=None, goal_dice=0.):
    head.eval()
    classes = len(weights)
    confusion = torch.zeros((classes,classes), device=device)
    seam_totals = torch.zeros((3,), device=device)
    total_loss = 0.
    if order is None:
        order = torch.arange(len(cache[0]))
    n = len(order)
    for *features,regions,seam in batches(cache, order, batch_size, device):
        regions = regions[:, :classes]
        mask_logits, seam_logits = head(*features)
        total_loss += float(loss_fn(mask_logits,seam_logits,regions,seam,weights,goal_dice))*len(regions)
        predicted = F.one_hot(mask_logits.argmax(dim=1),classes).float().reshape(-1,classes)
        truth = regions.permute(0,2,3,1).reshape(-1,classes)
        confusion += truth.T @ predicted
        prediction = (seam_logits[:,0] >= 0.).float()*seam[:,1]
        seam_totals += torch.stack(((prediction*seam[:,0]).sum(), prediction.sum(), seam[:,0].sum()))
    c = confusion.cpu().numpy()
    seam_hit, seam_pred, seam_true = seam_totals.cpu().tolist()
    values = ious(c)
    result = dict(val_loss=total_loss/n, val_miou_coarse=float(values.mean()),
                  val_seam_f1_coarse=2*seam_hit/max(1.,seam_pred+seam_true))
    if classes == len(LITE_FIELD_CLASSES):
        result["val_goal_iou_coarse"] = float(values[LITE_FIELD_CLASSES.index("goal")])
    return result


@torch.no_grad()
def validate_full(model, root, rows, output, device, labels=FIELD_CLASSES):
    model.eval()
    classes = len(labels)
    confusion = np.zeros((classes,classes), dtype=np.int64)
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
            confusion += np.bincount(classes*truth[mask].astype(np.int64)+pred[mask],
                                     minlength=classes**2).reshape(classes,classes)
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
            if key in (*sample_types, "real") and key not in selected:
                image = read_image(root/row["images"])
                overlays = []
                for region_labels, edge in ((truth, target),(pred,line)):
                    out = image.copy()
                    foreground = mask & (region_labels < classes)
                    out[foreground] = (.58*image[foreground]+.42*palette[region_labels[foreground]]).astype(np.uint8)
                    out[edge] = (50,250,255)
                    overlays.append(out)
                selected[key] = np.hstack((image,*overlays))

    preview = np.full((47+len(selected)*322,1248,3),28,dtype=np.uint8)
    for i,title in enumerate(("CAMERA","GROUND TRUTH","HEAD PREDICTION")):
        cv2.putText(preview,title,(14+416*i,30),0,.68,(238,245,250),2,cv2.LINE_AA)
    for i,key in enumerate(key for key in (*sample_types, "real") if key in selected):
        top=47+322*i
        preview[top:top+320] = selected[key]
    if not cv2.imwrite(str(output/"验证集预测.png"),preview):
        raise OSError("Could not save validation preview")
    precision = hits_pred/max(1,predicted_count)
    recall = hits_true/max(1,true_count)
    present=(confusion.sum(axis=1)>0 if labels == LITE_FIELD_CLASSES
             else np.ones(classes,dtype=bool))
    values=ious(confusion)
    return dict(miou=float(values[present].mean()) if any(present) else None,
                iou_by_class={label:float(value) if supported else None
                              for label,value,supported in zip(labels,values,present,strict=True)},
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
    parser.add_argument("--real-weight",type=int,default=1,
                        help="Repeat real training samples within each epoch")
    parser.add_argument("--balanced-val", action="store_true",
                        help="Give real and simulated validation mIoU equal weight when selecting a checkpoint")
    parser.add_argument("--init-head", type=Path, help="Initialize from a head with the same labels and feature layers")
    parser.add_argument("--lr", type=float, default=.004)
    parser.add_argument("--goal-weight", type=float, default=1.,
                        help="Additional loss weight for the compact goal class")
    parser.add_argument("--goal-dice", type=float, default=0., help="Dice loss weight for the compact goal class")
    parser.add_argument("--prefer-goal", action="store_true",
                        help="Give goal IoU precedence when selecting a checkpoint")
    parser.add_argument("--architecture", choices=FIELD_HEADS, default="standard")
    parser.add_argument("--device",default="mps" if torch.backends.mps.is_available() else "cpu")
    args=parser.parse_args()
    if min(args.epochs,args.batch,args.features_batch,args.real_weight) < 1 or args.out.resolve().is_relative_to(REPO):
        parser.error("Use positive training sizes and a new output directory outside the repo.")
    if not (np.isfinite(args.lr) and args.lr >= .00025
            and np.isfinite(args.goal_weight) and args.goal_weight > 0
            and np.isfinite(args.goal_dice) and args.goal_dice >= 0):
        parser.error("Use finite learning rate >= 0.00025, a positive goal weight and nonnegative Dice weight.")
    args.out.mkdir(parents=True,exist_ok=False)
    device=torch.device(args.device)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(4569)
    rng=torch.Generator().manual_seed(4569)
    dataset=json.loads((args.data/"dataset.json").read_text())
    labels = tuple(dataset["labels"])
    if labels not in (FIELD_CLASSES, LITE_FIELD_CLASSES) or dataset["ignore"] != IGNORE_LABEL:
        parser.error("Unsupported field label schema.")
    if labels != LITE_FIELD_CLASSES and (args.goal_weight != 1. or args.goal_dice or args.prefer_goal):
        parser.error("Goal-focused training options require the compact label schema")
    items=[json.loads(s) for s in (args.data/"samples.jsonl").read_text().splitlines()]
    rows={split:sorted((r for r in items if r["split"]==split),key=lambda r:r["index"]) for split in ("train","val")}
    validation_indices = {}
    if args.balanced_val:
        validation_indices = {domain: torch.tensor(
            [i for i, row in enumerate(rows["val"]) if row.get("domain") == domain], dtype=torch.long)
            for domain in ("real", "sim")}
        if any(len(indices) == 0 for indices in validation_indices.values()):
            parser.error("--balanced-val requires real and simulated validation samples")
    digest=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    net=FrozenYoloField.from_checkpoint(args.checkpoint,region_classes=len(labels),architecture=args.architecture)
    if args.init_head is not None:
        initial = torch.load(args.init_head, map_location="cpu", weights_only=True)
        if (tuple(initial["labels"]) != labels or tuple(initial["feature_layers"]) != net.feature_layers
                or initial.get("architecture","standard") != args.architecture):
            parser.error("Initial head has incompatible labels, feature layers or architecture")
        net.field_head.load_state_dict(initial["state_dict"])
    state_before={k:v.clone() for k,v in net.detector.state_dict().items()}
    x=input_batch(args.data,rows["val"][:3])
    with torch.no_grad():
        yolo_before=net.detector(x)[0].clone()
    net.to(device)
    training={name:cache_features(net.detector,args.data,rows[name],args.features_batch,device,name,len(labels),
                                  pooled_rgb=net.field_head.uses_pooled_rgb,feature_layers=net.feature_layers,
                                  paint_targets=net.field_head.uses_paint_targets)
              for name in ("train","val")}
    class_freq = training["train"][-2][:,:len(labels)].sum(dim=(0,2,3))
    class_weights=(class_freq.max()/class_freq.clamp_min(1.)).pow(.35).clamp_max(4.)
    if labels == LITE_FIELD_CLASSES:
        class_weights[labels.index("goal")] *= args.goal_weight
    weights=class_weights.to(device)
    train_indices=torch.arange(len(rows["train"]))
    if args.real_weight > 1:
        repeats=torch.tensor([args.real_weight if row.get("domain")=="real" else 1
                              for row in rows["train"]])
        train_indices=torch.repeat_interleave(train_indices,repeats)
    optimizer=torch.optim.AdamW(net.field_head.parameters(),lr=args.lr,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=.00025)
    best=-1.
    best_epoch=0
    start=time.monotonic()
    with (args.out/"epochs.jsonl").open("x",buffering=1) as history:
        for epoch in range(1,args.epochs+1):
            net.train()
            total=0.
            order=train_indices[torch.randperm(len(train_indices),generator=rng)]
            for *features,regions,seam in batches(training["train"],order,args.batch,device):
                if net.field_head.uses_paint_targets:
                    logits,seam_logits,paint_logits=net.field_head(*features, with_paint=True)
                    paint = regions[:,len(labels):]
                    paint_loss = -(paint * paint_logits.log_softmax(dim=1)).sum() / paint.sum().clamp_min(1.)
                else:
                    logits,seam_logits=net.field_head(*features)
                    paint_loss = 0.
                loss=loss_fn(logits,seam_logits,regions[:,:len(labels)],seam,weights,args.goal_dice) + .2*paint_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += float(loss.detach())*len(regions)
            scheduler.step()
            record=dict(epoch=epoch,train_loss=total/len(order),
                        **validate_coarse(net.field_head,training["val"],args.batch,device,weights,goal_dice=args.goal_dice))
            selection_score = record["val_miou_coarse"]
            goal_score = record.get("val_goal_iou_coarse", 0.)
            if validation_indices:
                for domain, indices in validation_indices.items():
                    domain_metrics = validate_coarse(net.field_head, training["val"],
                                                     args.batch, device, weights, order=indices,goal_dice=args.goal_dice)
                    record.update({f"{domain}_{key}": value for key,value in domain_metrics.items()})
                selection_score = (record["real_val_miou_coarse"] + record["sim_val_miou_coarse"]) / 2.
                if args.prefer_goal:
                    goal_score = .65*record["real_val_goal_iou_coarse"] + .35*record["sim_val_goal_iou_coarse"]
            if args.prefer_goal:
                selection_score = .65*goal_score + .35*selection_score
            record["selection_score"] = selection_score
            history.write(json.dumps(record,allow_nan=False)+"\n")
            print(f"epoch {epoch:02d}/{args.epochs} loss {record['train_loss']:.4f} "
                  f"val mIoU {record['val_miou_coarse']:.1%} seam F1 {record['val_seam_f1_coarse']:.1%}",flush=True)
            if selection_score > best:
                best=selection_score
                best_epoch=epoch
                torch.save(dict(state_dict=net.field_head.state_dict(),epoch=epoch,yolo_sha256=digest,
                                labels=labels,feature_layers=net.feature_layers,
                                architecture=args.architecture),args.out/"field_head.pt")
    saved=torch.load(args.out/"field_head.pt",map_location="cpu",weights_only=True)
    net.field_head.load_state_dict(saved["state_dict"])
    results=validate_full(net,args.data,rows["val"],args.out,device,labels)
    for domain in ("sim","real"):
        subset=[row for row in rows["val"] if row.get("domain")==domain]
        if subset:
            domain_out=args.out/domain
            domain_out.mkdir()
            results[domain]=validate_full(net,args.data,subset,domain_out,device,labels)
    net.cpu().eval()
    with torch.no_grad():
        assert torch.equal(yolo_before,net(x)[0][0])
    assert all(torch.equal(before,net.detector.state_dict()[name]) for name,before in state_before.items())
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()==digest
    results.update(best_epoch=best_epoch, epochs=args.epochs,device=args.device,seed=4569,
                   train_images=len(rows["train"]),val_images=len(rows["val"]),real_weight=args.real_weight,
                   yolo_frozen_exact=True, balanced_validation=args.balanced_val,
                   lr=args.lr, goal_weight=args.goal_weight,
                   goal_dice=args.goal_dice, prefer_goal=args.prefer_goal, architecture=args.architecture,
                   initial_head=str(args.init_head) if args.init_head else None,
                   yolo_checkpoint=str(args.checkpoint),yolo_sha256=digest,torch_version=torch.__version__,
                   data_path=str(args.data),class_weights=class_weights.tolist(),
                   train_wall_s=time.monotonic()-start)
    (args.out/"result.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(json.dumps(results,indent=2),flush=True)


if __name__=="__main__":
    main()

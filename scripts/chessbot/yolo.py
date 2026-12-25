"""Fixed-shape NCNN, one class piece. No hardware/control access."""
from pathlib import Path
import time
import numpy as np,cv2,ncnn
cv2.setNumThreads(1)

def prepare(image,wh):
 w,h=wh;ih,iw=image.shape[:2];r=min(w/iw,h/ih);nw,nh=round(iw*r),round(ih*r);left,top=round((w-nw)/2-.1),round((h-nh)/2-.1)
 resize=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR) if (nw,nh)!=(iw,ih) else image
 padded=cv2.copyMakeBorder(resize,top,h-nh-top,left,w-nw-left,cv2.BORDER_CONSTANT,value=(114,114,114));assert padded.shape==(h,w,3)
 tensor=np.ascontiguousarray(padded[:,:,::-1].transpose(2,0,1),dtype=np.float32)/255.
 return ncnn.Mat(tensor).clone(),(r,left,top,iw,ih)

class Detector:
 def __init__(self,folder,wh,threads=2,precision="fp32"):
  if precision not in ("fp32", "fp16"):
   raise ValueError(f"unsupported NCNN precision: {precision}")
  self.wh=tuple(wh);self.output_shape=(5,sum((wh[0]//s)*(wh[1]//s) for s in [8,16,32]));self.net=ncnn.Net()
  opt=self.net.opt
  opt.num_threads=threads
  opt.use_vulkan_compute=False
  opt.use_fp16_storage=precision=="fp16"
  opt.use_fp16_arithmetic=precision=="fp16"
  opt.use_fp16_packed=precision=="fp16"
  assert self.net.load_param(str(Path(folder)/'model.ncnn.param'))==0 and self.net.load_model(str(Path(folder)/'model.ncnn.bin'))==0
 def forward(self,mat):
  start=time.perf_counter_ns()
  with self.net.create_extractor() as ex:
   assert ex.input('in0',mat)==0;code,blob=ex.extract('out0');assert code==0;end=time.perf_counter_ns();raw=np.array(blob,dtype=np.float32,copy=True)
  assert raw.shape==self.output_shape and np.isfinite(raw).all()
  return raw,(end-start)/1e6

def postprocess(raw,tf,conf=.25,iou=.7):
 scale,left,top,iw,ih=tf;idx=np.flatnonzero(raw[4]>=conf)
 if not len(idx):return []
 p=raw[:4,idx].T;valid=(p[:,2]>0)&(p[:,3]>0);p=p[valid];scores=raw[4,idx][valid];boxes=p.copy();boxes[:,:2]-=p[:,2:]/2;keep=cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),conf,iou);out=[]
 for i in np.asarray(keep).reshape(-1)[:300]:
  x,y,w,h=boxes[i];b=[float(np.clip((x-left)/scale,0,iw)),float(np.clip((y-top)/scale,0,ih)),float(np.clip((x+w-left)/scale,0,iw)),float(np.clip((y+h-top)/scale,0,ih))];out.append({'class':0,'confidence':float(scores[i]),'box':b})
 return out

def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));return float(inter/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter))


def join_split_piece_boxes(detections):
    """Join an isolated, wide face box to its overlapping lower body box."""
    if len(detections) < 2:
        return detections
    boxes = np.asarray([d["box"] for d in detections], dtype=np.float32)
    width, height = (boxes[:, 2:] - boxes[:, :2]).T
    confidence = np.asarray([d["confidence"] for d in detections])
    x_overlap = np.minimum(boxes[:, None, 2], boxes[None, :, 2]) - np.maximum(
        boxes[:, None, 0], boxes[None, :, 0])
    y_overlap = boxes[:, None, 3] - boxes[None, :, 1]
    # Rows are faces. Columns start inside the lower portion of the face and
    # extend below it. Require a weaker bottom fragment and near containment
    # in X so adjoining, mostly complete detections remain independent.
    matches = ((width[:, None] >= 3.0 * height[:, None])
               & (height[:, None] > 0)
               & (height[None, :] >= 1.30 * height[:, None])
               & (width[None, :] >= .75 * width[:, None])
               & (width[None, :] <= 1.20 * width[:, None])
               & (x_overlap >= .92 * np.minimum(width[:, None], width[None, :]))
               & (y_overlap >= .22 * height[:, None])
               & (y_overlap <= .45 * height[:, None])
               & (confidence[None, :] <= .70 * confidence[:, None]))
    faces, bodies = np.nonzero(matches & (matches.sum(axis=0) == 1)
                               & (matches.sum(axis=1)[:, None] == 1))
    shared = set(faces) & set(bodies)
    replacements, removed = {}, set()
    for face, body in zip(faces, bodies):
        if face in shared or body in shared:
            continue
        combined = [*np.minimum(boxes[face, :2], boxes[body, :2]).tolist(),
                    *np.maximum(boxes[face, 2:], boxes[body, 2:]).tolist()]
        replacements[face] = {**detections[face], "box": combined}
        removed.add(body)
    return [replacements.get(i, detection) for i, detection in enumerate(detections)
            if i not in removed]


def suppress_top_fragments(detections, *, min_small_coverage, max_area_ratio,
                           max_bottom_fraction, separate_child_iou, top_overhang=None):
    """Keep the body box when a smaller detection only covers its top surface."""
    detections = join_split_piece_boxes(detections)
    if len(detections) < 2:
        return detections
    boxes = np.asarray([d["box"] for d in detections], dtype=np.float32)
    size = np.maximum(boxes[:, 2:] - boxes[:, :2], 0.)
    area = size.prod(axis=1)
    width, height = size.T
    confidence = np.asarray([d["confidence"] for d in detections])
    start = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    end = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    overlap_size = np.maximum(end-start, 0.)
    intersection = overlap_size.prod(axis=2)
    # Rows are potential whole-piece boxes, columns are potential fragments.
    smaller = (area[None, :] > 0) & (area[None, :] <= max_area_ratio * area[:, None])
    bottom_offset = boxes[None, :, 3] - boxes[:, None, 1]
    children = ((intersection >= min_small_coverage * area[None, :])
                & (bottom_offset <= max_bottom_fraction * size[:, None, 1]))
    # Compact body boxes can contain several disjoint pieces of lettering.
    # Remove those before checking for several independent bodies in a wide box.
    face_details = (smaller
                    & (width[:, None] <= 2.6 * height[:, None])
                    & (intersection >= .90 * area[None, :])
                    & (area[None, :] <= .24 * area[:, None])
                    & (height[None, :] <= .42 * height[:, None])
                    & (bottom_offset <= .48 * height[:, None])
                    & (confidence[None, :] <= .85 * confidence[:, None]))
    if top_overhang:
        center = (boxes[:, 0] + boxes[:, 2]) * .5
        above = boxes[:, None, 1] - boxes[None, :, 1]
        children |= ((above > 0.)
                     & (above <= top_overhang["max_top_fraction"] * height[:, None])
                     & (bottom_offset <= top_overhang["max_bottom_fraction"] * height[:, None])
                     & (height[None, :] <= top_overhang["max_height_ratio"] * height[:, None])
                     & (width[None, :] >= top_overhang["min_width_ratio"] * width[:, None])
                     & (np.abs(center[:, None] - center[None, :])
                        <= top_overhang["max_center_offset"] * width[:, None])
                     & (overlap_size[:, :, 0] >= top_overhang["min_x_coverage"] * width[None, :])
                     & (overlap_size[:, :, 1] >= top_overhang["min_y_coverage"] * height[None, :]))
    children &= smaller
    drop = set()
    for parent in np.argsort(-area):
        if parent in drop:
            continue
        drop.update(np.flatnonzero(face_details[parent]))
        ids = [i for i in np.flatnonzero(children[parent]) if i not in drop]
        if len(ids) > 1:
            overlap = intersection[np.ix_(ids, ids)]
            union = area[ids, None] + area[None, ids] - overlap
            # A broad box may cover several separate pieces in a pile.
            if (overlap / union)[np.triu_indices(len(ids), k=1)].min() < separate_child_iou:
                continue
        drop.update(ids)
    return [d for index, d in enumerate(detections) if index not in drop]


def summarize(values):
 a=np.asarray(values,float);return {'samples':len(a),'mean_ms':float(a.mean()),'p50_ms':float(np.percentile(a,50)),'p95_ms':float(np.percentile(a,95)),'FPS':float(1000/a.mean())}

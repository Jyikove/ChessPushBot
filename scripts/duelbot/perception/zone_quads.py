"""Fit free quadrilaterals to the visible ground labels."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ZoneFit:
    goal: np.ndarray | None
    strips: tuple[np.ndarray, ...]
    front_line: np.ndarray | None
    entry: np.ndarray | None


class ZoneQuads:
    def __init__(self, floor_x, floor_y, valid):
        self.x = floor_x
        self.y = floor_y
        self.xy = np.stack(np.meshgrid(floor_x, floor_y), axis=-1)
        self.valid = valid
        self.spacing = self.xy[1,1]-self.xy[0,0]
        self.visible_corner = cv2.erode(valid.astype(np.uint8),np.ones((5,5),np.uint8),
                                        borderType=cv2.BORDER_CONSTANT,borderValue=0)

    def _transitions(self, first, second, axis):
        points = []
        for dim, (a, b) in enumerate((
            ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
            ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
        )):
            if abs(axis[dim]) < .35:
                continue
            forward = first[a] & second[b]
            backward = second[a] & first[b]
            selected = forward if axis[dim]>0 else backward
            points.append((self.xy[a][selected]+self.xy[b][selected])*.5)
        return np.concatenate(points)

    def raster(self, points):
        grid = (points-self.xy[0,0])/self.spacing
        mask = np.zeros(self.valid.shape,np.uint8)
        cv2.fillPoly(mask,[np.rint(grid).astype(np.int32)],1)
        return (mask!=0)&self.valid

    def fit_quads(self, selected, visible, limit):
        """Fit up to limit quadrilaterals to the supported visible regions."""
        connected = cv2.morphologyEx(selected.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        connected &= self.valid
        contours,_ = cv2.findContours(connected,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours,key=cv2.contourArea,reverse=True)
        result = []
        for contour in contours[:limit]:
            if cv2.contourArea(contour)<35:
                continue
            region = np.zeros(connected.shape,np.uint8)
            cv2.drawContours(region,[contour],0,1,cv2.FILLED)
            sample = selected & (region!=0)
            best = None
            evaluated = set()
            for outline in (contour,cv2.convexHull(contour)):
                length = cv2.arcLength(outline,True)
                for ratio in (.012,.018,.025,.033,.043,.056,.071):
                    corners = cv2.approxPolyDP(outline,length*ratio,True).reshape(-1,2)
                    if len(corners)!=4:
                        continue
                    key = tuple(sorted(map(tuple,corners)))
                    if key in evaluated:
                        continue
                    evaluated.add(key)
                    quad = self.xy[corners[:,1],corners[:,0]]
                    if np.min(np.linalg.norm(quad-np.roll(quad,1,axis=0),axis=1))<.05:
                        continue
                    fitted = self.raster(quad)
                    union = (sample|fitted)&visible
                    score = np.count_nonzero(sample&fitted)/max(1,np.count_nonzero(union))
                    if best is None or score>best[0]:
                        best = (score,quad)
            if best is not None and best[0]>=.65:
                result.append(best[1])
        return result

    @staticmethod
    def _front_line(points, inward):
        if len(points)<7:
            return None
        across = np.array((-inward[1],inward[0]))
        u,v = points@inward,points@across
        best = None
        for offset in np.unique(np.round(u/.015)*.015):
            keep = abs(u-offset)<=.032
            if keep.sum()<7:
                continue
            a,b = np.quantile(v[keep],(.05,.95))
            score = (int(keep.sum()),b-a)
            if b-a>=.14 and (best is None or score>best[0]):
                best = (score,np.outer((a,b),across)+np.median(u[keep])*inward)
        return None if best is None else best[1]

    def _entry(self, quad, evidence, shoulders, inward):
        best = None
        if len(evidence)<8 or not len(shoulders):
            return None
        for a,b in zip(quad,np.roll(quad,-1,axis=0),strict=True):
            delta = b-a
            length = np.linalg.norm(delta)
            if (length<.25 or abs(delta@inward)>.36*length
                    or ((a+b)*.5-quad.mean(axis=0))@inward<.035):
                continue
            along = (evidence-a)@delta/(length*length)
            distance = np.linalg.norm(evidence-a-along[:,None]*delta,axis=1)
            support = along[(distance<.04)&(along>=-.05)&(along<=1.05)]
            ends = np.stack((a,b))
            endpoints = np.rint((ends-self.xy[0,0])/self.spacing).astype(int)
            # A strong goal/floor edge alone may end where a piece hides the
            # goal. Check both corners against independent goal/strip edges.
            nearby = np.min(np.linalg.norm(ends[:,None]-shoulders,axis=2),axis=1)
            if (len(support)>=8 and np.ptp(support)>=.65 and
                    support.min()<=.22 and support.max()>=.78 and
                    np.max(nearby)<=.085 and
                    all(self.visible_corner[y,x] for x,y in endpoints)):
                score = len(support)
                if best is None or score>best[0]:
                    best = (score,np.stack((a,b)))
        return None if best is None else best[1]

    def fit(self, labels, goal_label, strip_label, relative_yaw, own_end):
        inward = np.array((np.cos(relative_yaw),-np.sin(relative_yaw)))*(1 if own_end else -1)
        goal = (labels==goal_label)&self.valid
        strip = (labels==strip_label)&self.valid
        floor = np.isin(labels,(1,6))&self.valid
        end = goal|strip
        if end.sum()<35:
            return None
        visible = floor|end
        goals = self.fit_quads(goal,visible,1)
        strips = tuple(self.fit_quads(strip,visible,2))
        front = self._front_line(self._transitions(end,floor,inward),inward)
        if not goals:
            return ZoneFit(None,strips,front,None)
        quad = goals[0]
        across = np.array((-inward[1],inward[0]))
        shoulders = np.concatenate((self._transitions(goal,strip,across),
                                    self._transitions(goal,strip,-across)))
        entry = self._entry(quad,self._transitions(goal,floor,inward),shoulders,inward)
        return ZoneFit(quad,strips,front,entry)

    def project_edges(self, points, camera, *, closed=True, clip_to_grid=True):
        """Clip the visible ground edges before projecting them."""
        points = np.asarray(points)
        following = np.roll(points,-1,axis=0) if closed else points[1:]
        rect = (round(1000*self.x[0]),round(1000*self.y[0]),
                round(1000*(self.x[-1]-self.x[0]))+1,round(1000*(self.y[-1]-self.y[0]))+1)
        output = []
        for a,b in zip(points[:len(following)],following,strict=True):
            if clip_to_grid:
                ok, lo, hi = cv2.clipLine(rect, tuple(np.rint(1000*a).astype(int)),
                                          tuple(np.rint(1000*b).astype(int)))
                if not ok:
                    continue
                a, b = np.asarray((lo, hi))/1000.
            xy = np.linspace(a,b,9)
            xyz = np.column_stack((xy,np.zeros(len(xy))))
            rays = (xyz-camera.camera_origin)@camera.optical_to_car
            image, _ = cv2.projectPoints(rays,np.zeros(3),np.zeros(3),camera.intrinsics,camera.distortion)
            pixels = np.rint(image.reshape(-1,2)).astype(int)
            for i,(p,q) in enumerate(zip(pixels[:-1],pixels[1:],strict=True)):
                if min(rays[i,2],rays[i+1,2])>.05:
                    visible, lo_px, hi_px = cv2.clipLine((0,0,640,480),tuple(p),tuple(q))
                    if visible:
                        output.append([list(lo_px),list(hi_px)])
        return output

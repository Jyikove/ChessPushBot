"""Fit field-end rectangles from ground labels and relative IMU heading."""
from dataclasses import dataclass

import cv2
import numpy as np

DEPTH_M = .40
GOAL_HALF_WIDTH_M = .30
STRIP_HALF_WIDTH_M = 1.


@dataclass(frozen=True)
class ZoneFit:
    basis: np.ndarray
    front: float
    anchor_span: tuple[float, float]
    center: float | None
    goal_mask: np.ndarray | None

    def body(self, points):
        return np.asarray(points) @ self.basis.T

    def rectangle(self, left, right):
        return self.body(((self.front, left), (self.front, right),
                          (self.front-DEPTH_M, right), (self.front-DEPTH_M, left)))

    def goal(self):
        if self.center is None:
            return None
        return self.rectangle(self.center-GOAL_HALF_WIDTH_M, self.center+GOAL_HALF_WIDTH_M)

    def strips(self):
        if self.center is None:
            return ()
        v = self.center
        return (self.rectangle(v-STRIP_HALF_WIDTH_M, v-GOAL_HALF_WIDTH_M),
                self.rectangle(v+GOAL_HALF_WIDTH_M, v+STRIP_HALF_WIDTH_M))


class ZoneQuads:
    def __init__(self, floor_x, floor_y, valid):
        self.x = floor_x
        self.y = floor_y
        self.xy = np.stack(np.meshgrid(floor_x, floor_y), axis=-1)
        self.valid = valid

    def _transitions(self, first, second, axis):
        points, advance = [], []
        for dim, (a, b, delta) in enumerate((
            ((slice(None), slice(None, -1)), (slice(None), slice(1, None)), self.x[1]-self.x[0]),
            ((slice(None, -1), slice(None)), (slice(1, None), slice(None)), self.y[1]-self.y[0]),
        )):
            forward = first[a] & second[b]
            backward = second[a] & first[b]
            if abs(axis[dim]) < .35:
                points.append(np.empty((0, 2)))
                advance.append(np.empty(0))
                continue
            selected = forward | backward
            points.append((self.xy[a][selected]+self.xy[b][selected])*.5)
            advance.append(np.where(forward[selected], 1., -1.)*axis[dim]*delta)
        return np.concatenate(points), np.concatenate(advance)

    @staticmethod
    def _line(votes, along, min_span):
        if len(votes) < 7:
            return None
        # Vote only for a narrow metric band. Isolated islands should not
        # determine the line if they disagree with the longer boundary.
        offsets = np.round(votes/.015)*.015
        best = None
        for offset in np.unique(offsets):
            keep = abs(votes-offset)<=.032
            if keep.sum()<7:
                continue
            low, high = np.quantile(along[keep], (.05,.95))
            if high-low < min_span:
                continue
            score = (keep.sum(),high-low)
            if best is None or score>best[0]:
                best = (score,float(np.median(votes[keep])),(float(low),float(high)))
        return None if best is None else best[1:]

    def fit(self, labels, goal_label, strip_label, relative_yaw, own_end):
        c, s = np.cos(relative_yaw), np.sin(relative_yaw)
        sign = 1. if own_end else -1.
        basis = np.array(((sign*c, s),(-sign*s, c)))
        goal = (labels==goal_label)&self.valid
        strip = (labels==strip_label)&self.valid
        field = np.isin(labels,(1,6))&self.valid
        end = goal | strip
        if end.sum()<35:
            return None
        front_points, direction = self._transitions(end,field,basis[:,0])
        front_uv = front_points[direction>0]@basis
        front = self._line(front_uv[:,0],front_uv[:,1],.14)
        if front is None:
            return None
        u, supported = front
        partial = ZoneFit(basis,u,supported,None,None)
        side_points, direction = self._transitions(goal,strip,basis[:,1])
        side_uv = side_points@basis
        reliable = (side_uv[:,0]>=u-DEPTH_M-.02)&(side_uv[:,0]<=u+.018)
        votes = side_uv[reliable,1]-np.sign(direction[reliable])*GOAL_HALF_WIDTH_M
        side_sign = direction[reliable]>0
        sides = (side_sign,~side_sign)
        lateral = [line for select in sides if (line := self._line(
            votes[select],side_uv[reliable,0][select],.075)) is not None]
        if not lateral or goal.sum()<35:
            return partial
        centers = [line[0] for line in lateral]
        if np.ptp(centers)>.065:
            return partial
        v = float(np.mean(centers))
        face_points, direction = self._transitions(goal,field,basis[:,0])
        face_uv = face_points[direction>0]@basis
        match = (abs(face_uv[:,0]-u)<.044)&(abs(face_uv[:,1]-v)<.33)
        support = face_uv[match,1]
        if len(lateral)==1 and (len(support)<12 or np.ptp(support)<.34
                               or abs(np.median(support)-v)>.13):
            return partial
        uv = self.xy@basis
        rectangle = ((uv[...,0]>=u-DEPTH_M)&(uv[...,0]<=u)
                     &(abs(uv[...,1]-v)<=GOAL_HALF_WIDTH_M)&self.valid)
        overlap = np.count_nonzero(rectangle&goal)
        expected = np.count_nonzero(rectangle&(field|end))
        if (overlap/max(1,np.count_nonzero(rectangle|goal)) < .43
                or overlap/max(1,expected)<.62 or overlap/goal.sum()<.55):
            return partial
        return ZoneFit(basis,u,supported,v,rectangle)

    def project_edges(self, points, camera, *, closed=True):
        """Clip the known ground edges to the grid and image, then project."""
        points = np.asarray(points)
        following = np.roll(points,-1,axis=0) if closed else points[1:]
        rect = (round(1000*self.x[0]),round(1000*self.y[0]),
                round(1000*(self.x[-1]-self.x[0]))+1,round(1000*(self.y[-1]-self.y[0]))+1)
        output = []
        for a,b in zip(points[:len(following)],following,strict=True):
            ok, lo, hi = cv2.clipLine(rect, tuple(np.rint(1000*a).astype(int)),
                                      tuple(np.rint(1000*b).astype(int)))
            if not ok:
                continue
            xy = np.linspace(lo,hi,9)/1000.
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

"""Fit the 600 mm central square from image evidence and calibrated camera rays."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from ..modeling.field_labels import FIELD_CLASSES

CENTRAL = FIELD_CLASSES.index("central_placement")
FLOOR = FIELD_CLASSES.index("floor")


@dataclass(frozen=True)
class SquareFit:
    mask: np.ndarray
    agreement: float
    contour_support: float
    center_body_m: tuple[float, float]
    angle_rad: float


class CentralSquare:
    CELL_M = .025
    SIDE_M = .60
    GRID_RADIUS_M = 3.7
    OUTPUT_HW = (320, 416)
    SCORE_HW = (80, 104)

    def __init__(self, camera):
        self.full_x, self.full_y, self.full_valid = self._floor(camera, self.OUTPUT_HW)
        x, y, valid = self._floor(camera, self.SCORE_HW)
        self.score_ids = np.flatnonzero(valid)
        xy = np.column_stack((x[valid], y[valid]))
        radius = math.ceil(self.GRID_RADIUS_M/self.CELL_M)
        self.offset = radius
        self.size = radius*2+1
        self.square_cells = round(self.SIDE_M/self.CELL_M)+1
        self.angles = np.linspace(0., math.pi/2, 15, endpoint=False)
        self.grids = []
        for angle in self.angles:
            rotated = xy @ self._basis(angle)
            coords = np.rint(rotated/self.CELL_M).astype(int)+self.offset
            self.grids.append(coords[:,1]*self.size+coords[:,0])

    @staticmethod
    def _basis(angle):
        c,s=math.cos(angle),math.sin(angle)
        return np.array(((c,-s),(s,c)))

    @staticmethod
    def _floor(camera, shape):
        h,w=shape
        ys,xs=np.indices(shape,dtype=np.float64)
        u=(xs+.5)*416/w*640/416-.5
        v=((ys+.5)*320/h-4)*480/312-.5
        pixels=np.stack((u,v),axis=-1).reshape(-1,1,2)
        k=np.asarray(camera["K"])
        distortion=np.asarray(camera["opencv_distortion"])
        undistorted=cv2.undistortPointsIter(pixels,k,distortion,None,None,
                  (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,30,1e-9)).reshape(-1,2)
        rays=np.column_stack((undistorted,np.ones(len(undistorted)))) @ np.asarray(camera["R_ground_optical"]).T
        origin=np.asarray(camera["camera_base_position_m"])
        z=rays[:,2]
        down=z<-.014
        xy=origin[:2] - rays[:,:2]*(origin[2]/np.where(down,z,-1.))[:,None]
        valid=(down & (v.ravel()>=0.) & (v.ravel()<480.)
               & (xy[:,0]>.09) & (xy[:,0]<3.6) & (np.linalg.norm(xy,axis=1)<3.65))
        return xy[:,0].reshape(shape),xy[:,1].reshape(shape),valid.reshape(shape)

    def fit(self, central_logit, contour_logit, eligible, threshold):
        score=central_logit.ravel()[self.score_ids]-threshold
        edge=contour_logit.ravel()[self.score_ids]
        usable=eligible.ravel()[self.score_ids]
        positives=(score>=0.) & usable
        if np.count_nonzero(positives)<12:
            return None
        region_weight=np.where(usable,np.tanh(score*.42),0.)
        contour_weight=np.where(usable,np.clip(edge+.65,0.,3.)/3.,0.)
        best_score=-math.inf
        best=None
        shape=(self.size,self.size)
        hist_count=self.size*self.size
        width=self.square_cells
        for index,cells in enumerate(self.grids):
            evidence=np.bincount(cells,region_weight,minlength=hist_count).astype(np.float32).reshape(shape)
            contour=np.bincount(cells,contour_weight,minlength=hist_count).astype(np.float32).reshape(shape)
            interior = cv2.boxFilter(evidence,-1,(width,width),normalize=False,borderType=cv2.BORDER_CONSTANT)
            outer_edge = cv2.boxFilter(contour,-1,(width+4,width+4),normalize=False,borderType=cv2.BORDER_CONSTANT)
            inner_edge = cv2.boxFilter(contour,-1,(width-4,width-4),normalize=False,borderType=cv2.BORDER_CONSTANT)
            value=interior+.65*(outer_edge-inner_edge)
            _,max_value,_,location=cv2.minMaxLoc(value)
            if max_value>best_score:
                best_score=max_value
                best=(index,location,cells)
        index,(gx,gy),cells=best
        local=(np.array((gx,gy))-self.offset)*self.CELL_M
        angle=float(self.angles[index])
        center=local @ self._basis(angle).T
        radius=self.SIDE_M/2
        a=(cells%self.size-gx)*self.CELL_M
        b=(cells//self.size-gy)*self.CELL_M
        distance=np.maximum(np.abs(a),np.abs(b))
        proposed=(distance<=radius) & usable
        overlap=int(np.count_nonzero(proposed & positives))
        union=int(np.count_nonzero(proposed | positives))
        agreement=overlap/max(1,union)
        edge_band=(np.abs(distance-radius)<=.05) & usable
        support=float(contour_weight[edge_band].sum()/max(1e-6,contour_weight.sum()))
        c,s=math.cos(angle),math.sin(angle)
        x,y=self.full_x-center[0],self.full_y-center[1]
        mask=(np.maximum(np.abs(c*x+s*y),np.abs(-s*x+c*y))<=radius) & self.full_valid
        return SquareFit(mask,agreement,support,tuple(center.tolist()),angle)

    def refine(self, baseline, coarse_full, eligible_score, central_logit, contour_logit, threshold):
        """Correct ambiguous pixels and return the accepted camera-relative fit."""
        fit = self.fit(central_logit, contour_logit, eligible_score, threshold)
        if fit is None or fit.agreement < .45 or fit.contour_support < .35:
            return baseline, None
        coarse_class = coarse_full.argmax(axis=0)
        full_logit = cv2.resize(central_logit, self.OUTPUT_HW[::-1], interpolation=cv2.INTER_LINEAR)
        change = (self.full_valid & ((coarse_class == CENTRAL) | (coarse_class == FLOOR))
                  & (np.abs(full_logit - threshold) <= 1.2))
        alternatives = coarse_full.copy()
        alternatives[CENTRAL] = -np.inf
        revised = np.where(fit.mask, CENTRAL, alternatives.argmax(axis=0))
        return np.where(change, revised, baseline), fit

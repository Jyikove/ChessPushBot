"""Near-opponent cue for the MuJoCo car assets, from onboard RGB only."""

import cv2
import numpy as np


def close_vehicle_mask(image):
    """Find the tall, dark chassis in close-up onboard simulation footage."""
    small = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    chassis = cv2.inRange(hsv, (75, 32, 24), (125, 255, 155))
    chassis[:28] = 0
    joined = cv2.morphologyEx(chassis, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    mask = np.zeros_like(chassis)
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if h < 84 or w < 54 or area < 2600 or y + h < 142:
            continue
        component = (labels[y:y+h, x:x+w] == label).astype(np.uint8)
        contour, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.fillConvexPoly(mask[y:y+h, x:x+w], cv2.convexHull(max(contour, key=cv2.contourArea)), 255)
    return mask


def orange_blade_mask(image):
    """Collect solid patches of the orange simulator blade, including clipped tips."""
    small = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    orange = cv2.inRange(hsv, (10, 125, 65), (26, 255, 255))
    joined = cv2.morphologyEx(orange, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    keep = (stats[:, cv2.CC_STAT_WIDTH] >= 7) & (stats[:, cv2.CC_STAT_HEIGHT] >= 4)
    keep &= stats[:, cv2.CC_STAT_AREA] >= 23
    keep[0] = False
    return np.where(keep[labels], orange, 0).astype(np.uint8)


def _box_crop(mask, box, image_shape):
    h, w = image_shape[:2]
    x0, y0, x1, y1 = box
    left, right = (max(0, min(320, round(x * 320 / w))) for x in (x0, x1))
    top, bottom = (max(0, min(240, round(y * 240 / h))) for y in (y0, y1))
    return mask[top:bottom, left:right]


def box_on_vehicle(mask, box, image_shape):
    crop = _box_crop(mask, box, image_shape)
    return crop.size > 0 and cv2.countNonZero(crop) >= .60 * crop.size


def box_on_blade(mask, box, image_shape):
    crop = _box_crop(mask, box, image_shape)
    if not crop.size:
        return False
    lower = crop[crop.shape[0] // 3:]
    return (cv2.countNonZero(crop) >= .22 * crop.size
            or cv2.countNonZero(lower) >= .36 * lower.size)


def observe_sim_vehicle(image):
    """Locate the orange blade and adjoining blue-grey body of a nearby robot."""
    small = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    blade = cv2.inRange(hsv, (8, 110, 65), (30, 255, 255))
    blade[:48] = blade[215:] = 0
    body = cv2.inRange(hsv, (74, 35, 23), (118, 255, 130))
    _, _, components, _ = cv2.connectedComponentsWithStats(blade)
    for x, y, width, height, area in sorted(components[1:], key=lambda row: -row[4]):
        if area < 520 or width < 35 or height < 9:
            continue
        left, right = max(0, x - 12), min(320, x + width + 12)
        top = max(0, y - 92)
        above = body[top:y, left:right]
        _, _, bodies, _ = cv2.connectedComponentsWithStats(above)
        if len(bodies) < 2:
            continue
        body_x, _, body_w, body_h, body_area = max(bodies[1:], key=lambda row: row[4])
        if body_area < 200 or body_w < 18 or body_h < 20:
            continue
        # Keep upper background outside the body and above the blade.
        mask = np.zeros((240, 320), np.uint8)
        mask[12:min(147, y - 6), 6:314] = 255
        body_left = max(0, left + body_x - 12)
        body_right = min(320, left + body_x + body_w + 12)
        mask[:, body_left:body_right] = 0
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        return (int(x), int(y), int(width), int(height)), gray, mask
    return None


def _background_tracks(previous, current):
    """Require tracked detail outside the car, so a blank scene stays unknown."""
    _, before, mask = previous
    _, after, new_mask = current
    corners = cv2.goodFeaturesToTrack(before, 48, .008, 5., mask=mask & new_mask)
    if corners is None or len(corners) < 6:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(before, after, corners, None)
    if moved is None or status is None:
        return None
    returned, back_status, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None)
    if returned is None or back_status is None:
        return None
    start, end = corners.reshape(-1, 2), moved.reshape(-1, 2)
    good = (status.ravel() == 1) & (back_status.ravel() == 1)
    good &= np.linalg.norm(returned.reshape(-1, 2) - start, axis=1) < .8
    if np.count_nonzero(good) < 6 or np.ptp(start[good, 0]) < 24:
        return None
    pixels = np.rint(end).astype(int)
    h, w = new_mask.shape
    good &= ((pixels[:, 0] >= 0) & (pixels[:, 0] < w) &
             (pixels[:, 1] >= 0) & (pixels[:, 1] < h))
    ids = np.flatnonzero(good)
    ids = ids[new_mask[pixels[ids, 1], pixels[ids, 0]] != 0]
    if len(ids) < 6 or np.ptp(start[ids, 0]) < 24:
        return None
    return start[ids], end[ids]


def stationary_background(previous, current):
    tracks = _background_tracks(previous, current)
    return tracks is not None and np.quantile(np.linalg.norm(tracks[1] - tracks[0], axis=1), .75) <= .8


def escape_background(image):
    # Limit tracking to the upper scene and exclude the opposing body and blade.
    small = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    blade = cv2.inRange(hsv, (8, 110, 65), (30, 255, 255))
    dark = (gray < 104).astype(np.uint8) * 255
    joined = cv2.morphologyEx(dark | blade, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    joined[:54] = 0  # Separate the chassis from the dark room above the arena wall.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    obstacle = np.zeros_like(gray)
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < 300 or np.count_nonzero(blade[labels == label]) < 80:
            continue
        # The camera housing and wheels can extend far beyond the detected blade.
        # Fill the outline, including gaps through which moving chassis edges show.
        contour, _ = cv2.findContours((labels == label).astype(np.uint8), cv2.RETR_EXTERNAL,
                                      cv2.CHAIN_APPROX_SIMPLE)
        cv2.fillConvexPoly(obstacle, cv2.convexHull(max(contour, key=cv2.contourArea)), 255)
        upper = np.flatnonzero(np.any(labels[54:73] == label, axis=0))
        if len(upper):
            obstacle[:73, max(0, upper[0]-16):upper[-1]+17] = 255
    obstacle = cv2.dilate(obstacle, np.ones((13, 13), np.uint8))
    mask = np.zeros_like(gray)
    mask[6:103, 6:314] = 255
    mask[obstacle != 0] = 0
    vehicle = observe_sim_vehicle(image)
    return vehicle[0] if vehicle is not None else None, gray, mask


def lateral_background(previous, current, direction, yaw_delta, vision):
    """Remove camera rotation before testing the static scene's bearing change."""
    tracks = _background_tracks(previous, current)
    if tracks is None or abs(yaw_delta) > .18:
        return None
    bearings = []
    for pixels in tracks:
        uv = cv2.undistortPoints((2. * pixels).reshape(-1, 1, 2),
                                 vision.intrinsics, vision.distortion).reshape(-1, 2)
        rays = np.column_stack((uv, np.ones(len(uv)))) @ vision.optical_to_car.T
        bearings.append(np.arctan2(rays[:, 1], rays[:, 0]))
    residual = np.arctan2(np.sin(bearings[1] - bearings[0] + yaw_delta),
                          np.cos(bearings[1] - bearings[0] + yaw_delta))
    if np.quantile(-direction * residual, .25) > .003:
        return "moving"
    if abs(yaw_delta) < .012 and np.quantile(abs(residual), .75) < .002:
        return "stationary"
    return None


def blade_clear_of_heading(box, yaw_delta, direction, vision):
    """Both visible blade ends must clear the original forward ray on the expected side."""
    if box is None or abs(yaw_delta) > .35:
        return False
    x, y, w, h = box
    uv = np.array([[[2.*x, 2.*y+h]], [[2.*(x+w), 2.*y+h]]])
    rays = cv2.undistortPoints(uv, vision.intrinsics, vision.distortion).reshape(2, 2)
    body = np.column_stack((rays, np.ones(2))) @ vision.optical_to_car.T
    angles = np.arctan2(body[:, 1], body[:, 0]) + yaw_delta
    return bool(np.min(-direction * angles) > np.deg2rad(7.))

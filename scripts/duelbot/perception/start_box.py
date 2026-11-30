"""Relative, three-valued evidence from the 300 mm painted launch box."""
import cv2
import numpy as np


_EDGE_SAMPLES = np.linspace(.07, .33, 17)
_EDGE_POINTS = np.array((
    np.column_stack((np.full(17, .05), _EDGE_SAMPLES)),
    np.column_stack((_EDGE_SAMPLES, np.full(17, .35))),
    np.column_stack((np.full(17, .35), _EDGE_SAMPLES)),
    np.column_stack((_EDGE_SAMPLES, np.full(17, .05))),
))
_NORMALS = np.array(((1., 0.), (0., 1.), (1., 0.), (0., 1.)))
_OFFSETS = np.array((-.025, -.010, -.005, 0., .005, .010, .025))
_TEMPLATE = _EDGE_POINTS[:, :, None, :] + _NORMALS[:, None, None, :] * _OFFSETS[None, None, :, None]


def box_evidence(camera, image, team, end_x, box_end_y, rotation):
    """Return True, False, or None for plausible camera-relative box placements."""
    xy = _TEMPLATE[None, ...] + np.column_stack(
        (np.full(len(box_end_y), end_x), box_end_y))[:, None, None, None, :]
    body = xy.reshape(-1, 2) @ rotation.T
    xyz = np.column_stack((body, np.zeros(len(body))))
    optical = (xyz - camera.camera_origin) @ camera.optical_to_car
    pixels, _ = cv2.projectPoints(optical, np.zeros(3), np.zeros(3),
                                 camera.intrinsics, camera.distortion)
    px, py = pixels.reshape(-1, 2).T
    height, width = image.shape[:2]
    usable = ((optical[:, 2] > .05) & (px >= 2) & (px < width - 2)
              & (py >= 160) & (py < height - 2))
    usable = usable.reshape(*xy.shape[:-1]).all(axis=-1)
    samples = cv2.remap(image, px.astype(np.float32).reshape(-1, 7),
                        py.astype(np.float32).reshape(-1, 7), cv2.INTER_LINEAR)
    red, green, blue = np.moveaxis(samples.reshape(*xy.shape[:-1], 3).astype(float), -1, 0)
    total = np.maximum(red + green + blue, 1.)
    favorite = red if team == "A" else blue
    chroma = (favorite - green) / total
    shoulders = np.minimum(total[..., 0], total[..., -1])
    paint = np.minimum(chroma[..., 0], chroma[..., -1])
    if team == "B":
        # The pale blue band's red deficit stays visible even when its
        # blue and green channels nearly coincide under the room lighting.
        red_chroma = (red - green) / total
        red_shoulders = red_chroma[..., (0, -1)]
        on_paint = ((red_shoulders >= -.048) & (red_shoulders < -.019)).all(axis=-1) & (paint >= -.010)
    else:
        on_paint = paint > .002
    continuous_paint = (
        (shoulders > 290.) & on_paint
        & (np.maximum(chroma[..., 0], chroma[..., -1]) < (.055 if team == "A" else .050))
    )
    supported = usable & continuous_paint
    line = ((chroma[..., 1:-1] >= .066)
            & (total[..., 1:-1] <= shoulders[..., None] - 45.)).any(axis=-1)
    hits = (line & supported).sum(axis=-1)
    line_edges = (hits >= 6) & (hits >= .50 * supported.sum(axis=-1))
    if np.any(line_edges & np.roll(line_edges, 1, axis=1)):
        return True
    # A missing line is evidence only if every plausible box placement
    # has two neighboring, unobstructed stretches of its perimeter in view.
    clear = supported.sum(axis=-1) >= 9
    if np.all(np.any(clear & np.roll(clear, 1, axis=1), axis=1)) and not np.any(hits >= 4):
        return False
    return None

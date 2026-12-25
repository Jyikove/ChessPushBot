"""Four-quadrant duel video. Physics telemetry here is for display only."""
import math

import cv2
import numpy as np

from flowchart import LiveFlowchart, TEAM_COLORS, TEAM_LABELS, displayed_phase
from video_settings import VIDEO_FPS

WIDTH, HEIGHT = 2560, 1664
PANEL_W, PANEL_H = WIDTH // 2, HEIGHT // 2
BACKGROUND = (18, 24, 34)
TEXT = (245, 248, 253)
DISPLAY_SMOOTHING_S = .25
VISUAL_LINES = (("goal", (75, 200, 255)), ("start", (245, 184, 66)),
                ("away_goal", (220, 125, 250)), ("entry_line", (145, 255, 100)),
                ("field_boundary", (246, 246, 245)))


def text(canvas, value, position, size=.84, color=TEXT, weight=2):
    cv2.putText(canvas, value, position, cv2.FONT_HERSHEY_SIMPLEX, size,
                color, weight, cv2.LINE_AA)


class DisplayMotion:
    """Time-based exponential averaging local to one camera panel."""

    def __init__(self):
        self.last = None

    def update(self, now, epoch, heading, speed, acceleration):
        if self.last is not None:
            previous_time, previous_epoch, old_heading, old_speed, old_acceleration = self.last
            if previous_epoch == epoch and now >= previous_time:
                alpha = -math.expm1(-(now - previous_time) / DISPLAY_SMOOTHING_S)
                heading_delta = (heading - old_heading + 180.) % 360. - 180.
                heading = (old_heading + alpha * heading_delta + 180.) % 360. - 180.
                speed = old_speed + alpha * (speed - old_speed)
                acceleration = old_acceleration + alpha * (acceleration - old_acceleration)
        self.last = (now, epoch, heading, speed, acceleration)
        return heading, speed, acceleration


class ExceptionBanners:
    """Each report appears on exactly one second of 24 fps video frames."""

    def __init__(self):
        self._alerts = {"A": [], "B": []}

    def add(self, side, reports, first_frame):
        names = dict.fromkeys(report.get("exception_name") or report["code"] for report in reports)
        self._alerts[side].extend((first_frame, name) for name in names)

    def at(self, side, frame):
        self._alerts[side] = [(start, label) for start, label in self._alerts[side]
                              if frame < start + VIDEO_FPS]
        return tuple(label for start, label in self._alerts[side] if start <= frame)


class DuelVideo:
    def __init__(self, env):
        self.flowchart = LiveFlowchart(PANEL_W, PANEL_H)
        self.alerts = ExceptionBanners()
        self.display_motion = (DisplayMotion(), DisplayMotion())
        self.overview_camera = env.m.camera("overview").id
        self.imu_sites = tuple(env.m.site(name).id for name in ("imu_body", "imu_body_B"))

    def kinematics(self, env, slot):
        dof = env.qvel[slot]
        speed = math.hypot(*env.d.qvel[dof:dof + 2])
        address = env.accel_addresses[slot]
        # Convert proper acceleration to the world frame, remove gravity's
        # contribution, and project onto the robot's positive body X axis.
        imu_to_world = env.d.site_xmat[self.imu_sites[slot]].reshape(3, 3)
        linear_world = imu_to_world @ env.d.sensordata[address:address + 3] + env.m.opt.gravity
        body_forward = env.d.xmat[env.cars[slot]].reshape(3, 3)[:, 0]
        return speed, float(body_forward @ linear_world)

    def frame(self, images, overview, points, env, telemetry, index):
        canvas = np.full((HEIGHT, WIDTH, 3), BACKGROUND, np.uint8)
        headings = []
        for slot, side in enumerate("AB"):
            camera = canvas[:PANEL_H, PANEL_W * slot:PANEL_W * (slot + 1)]
            speed, accel = self.kinematics(env, slot)
            status = telemetry[side]
            heading, speed, accel = self.display_motion[slot].update(
                env.time, env.epoch, status["heading_deg"], speed, accel)
            headings.append(heading)
            draw_camera(camera, images[slot], status, slot, speed, accel,
                        self.alerts.at(side, index), heading=heading)
        states = [displayed_phase(telemetry[side]) for side in "AB"]
        retries = [telemetry[side].get("overlay", {}).get("orbit_retry", False) for side in "AB"]
        canvas[PANEL_H:, :PANEL_W] = self.flowchart.render(states, retries)
        self.draw_overview(canvas[PANEL_H:, PANEL_W:], overview, points, env, headings)
        return cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

    def draw_overview(self, canvas, image, points, env, headings):
        bar = 62
        h, w = image.shape[:2]
        scale = PANEL_W / w
        crop_h = round((PANEL_H - bar) / scale)
        y0 = (h - crop_h) // 2
        canvas[bar:] = cv2.resize(image[y0:y0 + crop_h], (PANEL_W, PANEL_H - bar))
        camera = self.overview_camera
        rotation = env.d.cam_xmat[camera].reshape(3, 3)
        focal = h / (2 * math.tan(math.radians(env.m.cam_fovy[camera]) / 2))
        for slot, (team, color, heading) in enumerate(zip(TEAM_LABELS, TEAM_COLORS, headings, strict=True)):
            side = "AB"[slot]
            color_x = 25 + slot * (PANEL_W // 2)
            cv2.circle(canvas, (color_x + 9, 31), 8, color, -1, cv2.LINE_AA)
            text(canvas, f'{team}  {points[side]["points"]}', (color_x + 31, 42), 1.02)
            position = env.d.xpos[env.cars[slot]]
            angle = math.radians(heading)
            forward = np.array((math.cos(angle), math.sin(angle), 0.))
            world = np.stack((position, position + .15 * forward))
            view = (world - env.d.cam_xpos[camera]) @ rotation
            depth = -view[:, 2]
            if np.any(depth <= 0):
                continue
            x = (w / 2 + focal * view[:, 0] / depth) * scale
            y = (h / 2 - focal * view[:, 1] / depth - y0) * (PANEL_H - bar) / crop_h
            center = np.array((x[0], y[0]))
            delta = np.array((x[1] - x[0], y[1] - y[0]))
            length = np.linalg.norm(delta)
            if length < 1e-6:
                continue
            direction = delta / length
            tail = tuple(np.rint(center - 22 * direction).astype(int))
            tip = tuple(np.rint(center + 29 * direction).astype(int))
            field = canvas[bar:]
            cv2.arrowedLine(field, tail, tip, BACKGROUND, 11, cv2.LINE_AA, tipLength=.35)
            cv2.arrowedLine(field, tail, tip, color, 6, cv2.LINE_AA, tipLength=.35)


def draw_camera(canvas, image, status, slot, speed, acceleration, alerts, *, heading):
    color, team = TEAM_COLORS[slot], TEAM_LABELS[slot]
    bar = 56
    h, w = image.shape[:2]
    scale = PANEL_W / w
    camera = canvas[bar:]
    crop_height = min(h, round(camera.shape[0] / scale))
    crop_top = h - crop_height
    scale_y = camera.shape[0] / crop_height
    camera[:] = cv2.resize(image[crop_top:], (PANEL_W, camera.shape[0]))
    cv2.rectangle(canvas, (0, 0), (PANEL_W - 1, bar - 1), color, -1)
    text(canvas, team, (22, 38), .94)
    text(canvas, f'Yaw {heading:+.1f} deg', (245, 38))
    text(canvas, f'Speed {speed:.2f} m/s', (592, 38))
    text(canvas, f'Accel X {acceleration:+.2f} m/s^2', (914, 38))
    for detection in status["yolo"]:
        x1, y1, x2, y2 = detection["box"]
        if y2 < crop_top:
            continue
        a, c = round(x1 * scale), round(x2 * scale)
        b, d = round((y1 - crop_top) * scale_y), round((y2 - crop_top) * scale_y)
        mark = (80, 235, 140)
        cv2.rectangle(camera, (a, b), (c, d), BACKGROUND, 4, cv2.LINE_AA)
        cv2.rectangle(camera, (a, b), (c, d), mark, 2, cv2.LINE_AA)
        text(camera, f'{detection["confidence"]:.2f}', (a, max(18, b - 4)), .47, mark, 1)
    overlay = status.get("overlay", {})
    for name, mark in VISUAL_LINES:
        fitted_key = f"{name}_quad_lines"
        lines = overlay.get(fitted_key, overlay.get(name, []))
        if name == "entry_line" and len(lines):
            lines = [lines]
        for line in lines:
            coordinates = np.rint((np.asarray(line) - (0, crop_top)) * (scale, scale_y)).astype(np.int32)
            closed = len(coordinates) > 2 and name not in ("entry_line", "field_boundary")
            cv2.polylines(camera, [coordinates], closed, BACKGROUND, 5, cv2.LINE_AA)
            cv2.polylines(camera, [coordinates], closed, mark, 2, cv2.LINE_AA)
    if target := overlay.get("target"):
        x, y = target["pixel"]
        if 0 <= x < w and crop_top <= y < h:
            center = round(x * scale), round((y - crop_top) * scale_y)
            color = (255, 100, 203)
            cv2.circle(camera, center, 18, BACKGROUND, 7, cv2.LINE_AA)
            cv2.circle(camera, center, 18, color, 3, cv2.LINE_AA)
            label = max(8, min(center[0] + 22, PANEL_W - 78)), max(20, center[1] - 12)
            text(camera, "LOCK", label, .58, BACKGROUND, 4)
            text(camera, "LOCK", label, .58, color)
    for i, label in enumerate(alerts):
        top = 16 + i * 50
        label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .82, 2)[0][0]
        cv2.rectangle(camera, (16, top), (max(410, label_width + 47), top + 44), (117, 31, 45), -1)
        text(camera, label, (30, top + 31), .82)

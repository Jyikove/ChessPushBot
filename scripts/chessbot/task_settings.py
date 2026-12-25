"""Task settings shared by the console form and autonomous controller."""
import json
import math
import os
from tempfile import NamedTemporaryFile

# Label, unit, default, minimum, maximum, input step.
FIELDS = {
    "seconds": ("直行时间", "秒", 3., 0., 15., .1),
    "timing_leave_home": ("离家直行基准时间", "秒", 1.5, 0., 8., .1),
    "timing_leave_home_timeout": ("离家总时限", "秒", 4., .5, 15., .1),
    "timing_approach_timeout": ("接近棋子超时", "秒", 8., 1., 20., .1),
    "timing_orbit_timeout": ("绕棋总时限", "秒", 7., 1., 25., .1),
    "timing_scan_full_timeout": ("360° 扫描超时", "秒", 21., 1., 36., .1),
    "timing_scan_dwell": ("扫描每步停留", "秒", .5, .1, 2., .1),
    "timing_push_timeout": ("回家推送总时限", "秒", 14., 2., 40., .1),
    "timing_home_confirmation": ("近端墙确认得分区停留", "秒", .5, .1, 2., .1),
    "timing_backup": ("放弃推送后退基准时间", "秒", .65, .1, 2., .05),
    "timing_retreat": ("推完后撤基准时间", "秒", 1.4, .2, 3., .1),
    "timing_stall_backoff": ("卡顿重试倒车", "秒", .5, .1, 2., .1),
    "timing_stall_boost": ("卡顿重试满功率起步", "秒", .5, .1, 2., .1),
    "speed": ("前进速度指令", "m/s", .22, .01, .32, .01),
    "kp": ("比例增益 P", "", 2.9, 0., 10., .01),
    "ki": ("积分增益 I", "", .65, 0., 5., .01),
    "manual_forward": ("W 前进", "m/s", .32, .01, .32, .01),
    "manual_reverse": ("S 后退", "m/s", .32, .01, .32, .01),
    "manual_left": ("A 左移", "m/s", .32, .01, .32, .01),
    "manual_right": ("D 右移", "m/s", .32, .01, .32, .01),
    "manual_turn": ("K / L 转向", "rad/s", 2.9, .1, 2.9, .01),
    "detector_confidence": ("棋子检测框置信度阈值", "", .25, .01, .99, .01),
    "orbit_tangent": ("绕棋切向速度上限", "m/s", .24, .07, .32, .01),
    "orbit_turn": ("绕棋转向角速度上限", "rad/s", 1.55, .10, 2.90, .01),
    "orbit_radius": ("目标绕行距离", "m", .30, .18, .42, .01),
    "orbit_range_p": ("距离 P", "", 1.6, 0., 8., .01),
    "orbit_range_i": ("距离 I", "", 0., 0., 3., .01),
    "orbit_range_d": ("距离 D", "", 0., 0., 1., .01),
    "orbit_aim_p": ("朝向 P", "", 3.6, 0., 10., .01),
    "orbit_aim_i": ("朝向 I", "", 0., 0., 4., .01),
    "orbit_aim_d": ("朝向 D", "", 0., 0., 2., .01),
    "task_speed_percent": ("自动任务统一速度", "%", 100, 10, 100, 1),
    "spin_percent": ("手动原地旋转速度", "%", 100, 10, 100, 1),
    "impact_mean": ("平均减速度阈值", "m/s²", 1.50, .05, 20., .01),
    "impact_median": ("减速度中位数阈值", "m/s²", 1.20, .05, 20., .01),
    "impact_peak": ("撞墙减速度峰值阈值", "m/s²", 3., .05, 40., .01),
    "impact_window": ("检测窗口", "个采样", 3, 1, 25, 1),
    "impact_skip": ("前进起步时忽略", "个采样", 20, 0, 100, 1),
    "kd": ("微分增益 D", "", .18, 0., 2., .01),
}
DEFAULTS = {key: row[2] for key, row in FIELDS.items()}


def validate(values):
    if not isinstance(values, dict) or values.keys() != FIELDS.keys():
        raise ValueError("参数不完整")
    for key, value in values.items():
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not FIELDS[key][3] <= value <= FIELDS[key][4]):
            raise ValueError(f"参数超出范围：{FIELDS[key][0]}")
    for key in ("impact_window", "impact_skip"):
        if type(values[key]) is not int:
            raise ValueError(f"{FIELDS[key][0]}必须为整数")
    return dict(values)


def load(path):
    if not path.exists():
        return DEFAULTS.copy()
    saved = json.loads(path.read_text())
    if isinstance(saved, dict):
        saved.pop("timing_scan_half_timeout", None)
        saved = {key: value for key, value in saved.items() if not key.startswith("stage_")
                 and key not in ("timing_side_extract_timeout", "timing_start_strip_extract_timeout")}
    return validate({**DEFAULTS, **saved})


def save(path, values):
    checked = validate(values)
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as file:
        try:
            json.dump(checked, file, indent=2)
            file.flush()
            os.fsync(file.fileno())
            os.replace(file.name, path)
        finally:
            if os.path.exists(file.name):
                os.unlink(file.name)
    return checked

"""Render the English workflow with the exact active strategy phases."""
from dataclasses import dataclass
from html import escape
from pathlib import Path
import sys

import cv2
import numpy as np

RED = (210, 42, 64)
BLUE = (34, 100, 214)
TEAM_COLORS = (RED, BLUE)
TEAM_LABELS = ("RED", "BLUE")
HIGHLIGHT_COLORS = ((255, 89, 111), (75, 154, 255))
PURPLE = (191, 113, 255)
CHART_BACKGROUND = (8, 9, 12)
LIVE_LANES = (
    ("Opening & Search", (
        "DRIVE_FROM_START", "TURN_LEFT_90", "SCAN",
        "TURN_TO_PATROL", "PATROL_FORWARD", "APPROACH_TARGET",
    )),
    ("Orbit & Delivery", (
        "ORBIT_BEHIND_PIECE", "DRIVE_BEFORE_TURN", "TURN_TO_GOAL_180",
        "PUSH_TOWARD_GOAL",
        "PUSH_INTO_GOAL", "BACK_OFF_WALL", "REVERSE_AFTER_PUSH", "LEAVE_GOAL_AREA",
    )),
    ("Exception Recovery", (
        "REVERSE_TO_RETRY", "BREAK_DEADLOCK", "RECHECK_GOAL_ENTRY",
        "SHIFT_SEARCH_VIEW", "CLEAR_TURN_SPACE", "CORRECT_HEADING",
        "ESCAPE_BLOCKAGE", "REACQUIRE_GOAL", "RETRY_GOAL_PUSH",
    )),
)

# Accept saved telemetry and consoles still running the previous release.
LEGACY_PHASES = {
    "OPENING_FORWARD": "DRIVE_FROM_START",
    "OPENING_LEFT": "TURN_LEFT_90",
    "SCAN_HALF": "SCAN",
    "SCAN_180": "SCAN",
    "SCAN_FULL": "SCAN",
    "SCAN_360": "SCAN",
    "FACE_ZERO": "TURN_TO_PATROL",
    "ADVANCE": "PATROL_FORWARD",
    "APPROACH": "APPROACH_TARGET",
    "ORBIT_HOME": "ORBIT_BEHIND_PIECE",
    "PUSH_BACK": "PUSH_TOWARD_GOAL",
    "PICK_UP": "PUSH_TOWARD_GOAL",
    "COLLECT_ON_RETURN": "PUSH_TOWARD_GOAL",
    "PUSH_HOME": "PUSH_INTO_GOAL",
    "BACK_UP": "BACK_OFF_WALL",
    "RETREAT": "REVERSE_AFTER_PUSH",
    "LEAVE_HOME": "LEAVE_GOAL_AREA",
    "RECOVER_SEARCH": "SHIFT_SEARCH_VIEW",
    "RECOVER_TURN": "CORRECT_HEADING",
    "RECOVER_ESCAPE": "ESCAPE_BLOCKAGE",
    "RECOVER_ENTRY": "REACQUIRE_GOAL",
    "RECOVER_PUSH": "RETRY_GOAL_PUSH",
    "RECOVER_CLEARANCE": "CLEAR_TURN_SPACE",
    "STALL_BACKOFF": "REVERSE_TO_RETRY",
    "DEADLOCK_ESCAPE": "BREAK_DEADLOCK",
    "DEADLOCK_RECHECK": "RECHECK_GOAL_ENTRY",
    "RECOVER_VEHICLE": "BREAK_DEADLOCK",
    "RECHECK_DELIVERY": "RECHECK_GOAL_ENTRY",
    "INITIALIZE": "START_TASK",
}


def canonical_phase(state):
    return LEGACY_PHASES.get(state, state)


_LIVE_SIZE = (1280, 832)
_LEFT, _TOP, _CARD_WIDTH, _COLUMN_STEP = 24, 62, 392, 420
_ROWS_HEIGHT, _ROW_GAP, _BRANCH_GAP = 750, 17, 16

LIVE_NODES = {}
for col, (_, rows) in enumerate(LIVE_LANES):
    for row, slot in enumerate(rows):
        states = slot if isinstance(slot, tuple) else (slot,)
        width = (_CARD_WIDTH - _BRANCH_GAP * (len(states) - 1)) // len(states)
        for branch, state in enumerate(states):
            if state is not None:
                LIVE_NODES[state] = (
                    _LEFT + _COLUMN_STEP * col + branch * (width + _BRANCH_GAP),
                    _TOP + _ROWS_HEIGHT * row // len(rows),
                    width, _ROWS_HEIGHT // len(rows) - _ROW_GAP,
                )

_INK = (93, 122, 153)
_CARD = (17, 23, 33)
_LABEL = (232, 241, 250)
_CAPTION = (170, 191, 212)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


_SHORT_LABELS = {
    "DRIVE_FROM_START": "Drive Out",
    "TURN_LEFT_90": "Left 90",
    "SCAN": "Scan",
    "TURN_TO_PATROL": "Patrol Turn",
    "PATROL_FORWARD": "Patrol",
    "APPROACH_TARGET": "Approach",
    "ORBIT_BEHIND_PIECE": "Orbit",
    "DRIVE_BEFORE_TURN": "Advance",
    "TURN_TO_GOAL_180": "Turn 180",
    "PUSH_TOWARD_GOAL": "Push Back",
    "PUSH_INTO_GOAL": "Push Home",
    "BACK_OFF_WALL": "Back Off",
    "REVERSE_AFTER_PUSH": "Retreat",
    "LEAVE_GOAL_AREA": "Leave Home",
    "REVERSE_TO_RETRY": "Retry Backoff",
    "BREAK_DEADLOCK": "Deadlock",
    "RECHECK_GOAL_ENTRY": "Check Entry",
    "SHIFT_SEARCH_VIEW": "Shift View",
    "CLEAR_TURN_SPACE": "Make Room",
    "CORRECT_HEADING": "Realign",
    "ESCAPE_BLOCKAGE": "Unstick",
    "REACQUIRE_GOAL": "Find Goal",
    "RETRY_GOAL_PUSH": "Retry Push",
}


def phase_label(state):
    phase = canonical_phase(state)
    return _SHORT_LABELS.get(phase, phase.replace("_", " ").title())


def displayed_phase(telemetry):
    overlay = telemetry.get("overlay", {})
    return canonical_phase(overlay.get("recovery_phase") or overlay.get("vehicle_recovery_phase")
                           or telemetry["state"])


class LiveFlowchart:
    def __init__(self, width, height):
        self.scale = min(width / _LIVE_SIZE[0], height / _LIVE_SIZE[1])
        self.chart_size = round(_LIVE_SIZE[0] * self.scale)
        self.chart_height = round(_LIVE_SIZE[1] * self.scale)
        self.left = (width - self.chart_size) // 2
        self.top = (height - self.chart_height) // 2
        artwork = np.full((_LIVE_SIZE[1], _LIVE_SIZE[0], 3), CHART_BACKGROUND, np.uint8)
        for col, (title, _) in enumerate(LIVE_LANES):
            cv2.putText(artwork, title, (_LEFT + _COLUMN_STEP * col, 43), _FONT,
                        .87, _CAPTION, 2, cv2.LINE_AA)

        for state, (x, y, w, h) in LIVE_NODES.items():
            label = phase_label(state)
            (text_w, text_h), _ = cv2.getTextSize(label, _FONT, .94, 2)
            cv2.rectangle(artwork, (x, y), (x+w, y+h), _CARD, cv2.FILLED)
            cv2.rectangle(artwork, (x, y), (x+w, y+h), _INK, 1, cv2.LINE_AA)
            cv2.putText(artwork, label, (x+(w-text_w)//2, y+(h+text_h)//2), _FONT,
                        .94, _LABEL, 2, cv2.LINE_AA)

        self.base = np.full((height, width, 3), CHART_BACKGROUND, np.uint8)
        self.base[self.top:self.top + self.chart_height, self.left:self.left + self.chart_size] = (
            cv2.resize(artwork, (self.chart_size, self.chart_height), interpolation=cv2.INTER_AREA))
        self._key, self._frame = None, None

    def render(self, states, retries):
        states = tuple(map(canonical_phase, states))
        key = tuple((state, state == "ORBIT_BEHIND_PIECE" and retry)
                    for state, retry in zip(states, retries, strict=True))
        if key == self._key:
            return self._frame
        canvas = self.base.copy()
        active = {}
        for (state, _), color in zip(key, HIGHLIGHT_COLORS, strict=True):
            if state in LIVE_NODES:
                active[state] = PURPLE if state in active else color
        for state, color in active.items():
            x, y, w, h = LIVE_NODES[state]
            left = self.left + round(x * self.scale)
            top = self.top + round(y * self.scale)
            right = left + round(w * self.scale)
            bottom = top + round(h * self.scale)
            cv2.rectangle(canvas, (left - 2, top - 2), (right + 2, bottom + 2),
                          color, 4, cv2.LINE_AA)
        if ("ORBIT_BEHIND_PIECE", True) in key:
            x, y, _, h = LIVE_NODES["ORBIT_BEHIND_PIECE"]
            cv2.circle(canvas, (self.left + round((x + 19) * self.scale),
                                self.top + round((y + h//2) * self.scale)),
                       max(2, round(5 * self.scale)), _CAPTION, cv2.FILLED, cv2.LINE_AA)
        self._key, self._frame = key, canvas
        return canvas


@dataclass(frozen=True)
class Node:
    label: str
    chinese: str
    states: tuple[str, ...]
    rect: tuple[int, int, int, int]


NODES = {
    'open': Node('Opening','固定开局',('DRIVE_FROM_START','TURN_LEFT_90'),(24,151,282,37)),
    'search': Node('Search','搜索与排序',('SCAN','TURN_TO_PATROL','PATROL_FORWARD'),(24,213,282,37)),
    'approach_target': Node('Approach','接近并锁棋',('APPROACH_TARGET',),(24,275,282,37)),
    'orbit': Node('Orbit behind piece','绕后摆位',('ORBIT_BEHIND_PIECE',),(24,344,282,37)),
    'push': Node('Deliver','回家深推',('PUSH_TOWARD_GOAL','PUSH_INTO_GOAL'),(24,413,282,37)),
    'reverse_after_push': Node('Reverse after push','撤退',('REVERSE_AFTER_PUSH',),(24,482,282,37)),
    'leave': Node('Leave goal area','离开得分区',('LEAVE_GOAL_AREA',),(24,551,282,37)),
}
LINKS = (
    ((165,188),(165,213)), ((165,250),(165,275)),
    ((165,312),(165,344)),
    ((165,381),(165,413)), ((165,450),(165,482)), ((165,519),(165,551)),
    ((24,570),(12,570),(12,231),(24,231)),
    ((306,362),(323,362),(323,230),(306,230)),
)
STAGES = (
    ('0–60 秒','积累己方分数','保持原选棋顺序，优先己方 10 分、5 分棋。'),
    ('60–95 秒','机会明确时抢分','对方棋已在对方得分区时，比较抢分与回家送分的收益。'),
    ('95–120 秒','按剩余时间收尾','估计接近、摆位和推送用时，优先完成能赶在终场前的动作。'),
)


def write_svg(path):
    """Export the same node layout, enlarged with phase descriptions."""
    w,h=1160,850
    buf=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title">',
         '<title id="title">自主推棋决策流程</title>',
         '<defs><marker id="tip" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7Z" fill="#6682a3"/></marker></defs>',
         '<rect width="1160" height="850" fill="#101a2a"/>',
         '<g font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    def txt(x,y,label,size=16,color='#eaf1fa',weight=400):
        buf.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}">{escape(label)}</text>')
    txt(50,62,'自主推棋决策流程',33,weight=650)
    txt(52,93,'视觉识别 · IMU 航向与冲击 · 比赛剩余时间',16,'#a5bdd9')
    buf.append('<path d="M50 114H1110" stroke="#334962"/>')
    buf.append('<g transform="translate(40 -57) scale(1.23 1.16)">')
    for link in LINKS:
        vertices=' '.join(f'{x},{y}' for x,y in link)
        buf.append(f'<polyline points="{vertices}" fill="none" stroke="#6682a3" stroke-width="1.35" marker-end="url(#tip)"/>')
    for name,node in NODES.items():
        x,y,width,height=node.rect
        color='#7fddd2' if name in ('search','approach_target','push') else '#6e88a8'
        buf.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="7" fill="#1d3046" stroke="{color}"/>')
        txt(x+10,y+23,node.chinese,13,weight=600)
    txt(39,200,'动作结束',9,'#add1de')
    txt(35,261,'找到候选棋',9,'#add1de')
    txt(32,331,'接近目标',9,'#add1de')
    txt(99,411,'摆位完成',9,'#add1de')
    buf.append('</g>')
    txt(510,152,'按时间调整选棋',24,weight=630)
    for i,(time,name,detail) in enumerate(STAGES):
        y=174+114*i
        buf.append(f'<rect x="510" y="{y}" width="598" height="99" rx="12" fill="#192b42" stroke="#374f6a"/>')
        txt(530,y+27,time,13,'#75e1cc',650)
        txt(530,y+54,name,20,weight=650)
        txt(530,y+78,detail,15,'#b6c9e0')
    txt(510,563,'判断依据',23,weight=630)
    for i,line in enumerate(('己方得分区内的棋从候选中排除。','贴墙棋和对方得分区内的棋也按普通路线绕后。','正在推送或撤退时，等本轮动作结束再按新阶段选棋。','录像按控制状态高亮。车载图像按相机采样率更新。')):
        y=599+i*37
        buf.append(f'<circle cx="515" cy="{y-5}" r="3" fill="#75e1cc"/>')
        txt(530,y,line,16,'#b6c9e0')
    buf.append('</g></svg>')
    Path(path).write_text('\n'.join(buf)+'\n')

if __name__ == '__main__':
    write_svg(sys.argv[1])

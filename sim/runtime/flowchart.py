"""Shared state-to-node layout for the SVG and the live simulation sidebar."""
from dataclasses import dataclass
from html import escape
from pathlib import Path
import sys

import cv2
import numpy as np

WIDTH = 336
HEIGHT = 750
INK = (234,242,252)
MUTED = (159,177,200)
BG = (13,22,36)
ACCENT = ((92,226,201),(250,185,105))


@dataclass(frozen=True)
class Node:
    label: str
    chinese: str
    states: tuple[str, ...]
    rect: tuple[int, int, int, int]


NODES = {
    'open': Node('Opening','固定开局',('OPENING_FORWARD','OPENING_LEFT'),(24,151,282,37)),
    'search': Node('Search','搜索与排序',('SCAN_HALF','FACE_ZERO','ADVANCE','SCAN_FULL'),(24,213,282,37)),
    'approach': Node('Approach','接近并锁棋',('APPROACH',),(24,275,282,37)),
    'orbit': Node('Orbit home','绕后摆位',('ORBIT_HOME',),(24,344,130,37)),
    'side': Node('Orbit side','侧向摆位',('ORBIT_SIDE',),(176,344,130,37)),
    'push': Node('Deliver','回家深推',('DEEP_PUSH',),(24,501,130,37)),
    'side_push': Node('Side push','侧推与后撤',('SIDE_PUSH','SIDE_RETREAT'),(176,405,130,37)),
    'return': Node('Face home','调整回程航向',('FACE_HOME',),(176,466,130,37)),
    'retreat': Node('Retreat','撤退',('RETREAT',),(24,562,130,37)),
    'leave': Node('Leave zone','离开得分区',('LEAVE_HOME',),(24,623,130,37)),
}
INDEX = {state:key for key,node in NODES.items() for state in node.states}
LINKS = (
    ((165,188),(165,213)), ((165,250),(165,275)),
    ((165,312),(165,328),(89,328),(89,344)),
    ((165,328),(241,328),(241,344)),
    ((89,381),(89,501)), ((241,381),(241,405)),
    ((241,442),(241,466)), ((241,503),(241,519),(154,519)),
    ((89,538),(89,562)), ((89,599),(89,623)),
    ((24,642),(12,642),(12,231),(24,231)),
    ((306,425),(323,425),(323,230),(306,230)),
)
WAIT = {
    'OPENING_FORWARD':'5 s advance', 'OPENING_LEFT':'yaw settles near +90 deg',
    'SCAN_HALF':'target or half-turn', 'FACE_ZERO':'yaw settles near zero',
    'ADVANCE':'target or 2 s advance', 'SCAN_FULL':'target or full turn',
    'APPROACH':'range and bearing ready', 'ORBIT_HOME':'home alignment or retry',
    'ORBIT_SIDE':'side alignment or retry', 'SIDE_PUSH':'exit, impact or timeout',
    'SIDE_RETREAT':'0.65 s retreat', 'FACE_HOME':'home heading aligned',
    'DEEP_PUSH':'IMU impact or timeout', 'RETREAT':'1.4 s retreat',
    'LEAVE_HOME':'90 deg clear of home',
}
STAGES = (
    ('0–60 秒','积累己方分数','保持原选棋顺序，优先己方 10 分、5 分棋。'),
    ('60–95 秒','机会明确时抢分','对方棋已在对方得分区时，比较侧推抢分与回家送分的收益。'),
    ('95–120 秒','按剩余时间收尾','估计接近、摆位和推送用时，优先完成能赶在终场前的动作。'),
)


def _text(canvas, label, xy, size=.46, color=INK, thickness=1):
    cv2.putText(canvas,label,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,thickness,cv2.LINE_AA)


def sidebar(telemetry, strategy_ids):
    active = [(side,identity,telemetry[side]) for side,identity in zip('AB',strategy_ids,strict=True)
              if telemetry[side].get('overlay',{}).get('flowchart')]
    canvas = np.full((HEIGHT,WIDTH,3),BG,np.uint8)
    _text(canvas,'DECISION FLOW',(23,33),.68,INK,2)
    cv2.line(canvas,(22,45),(313,45),(42,60,81),1,cv2.LINE_AA)
    for i,(_,identity,item) in enumerate(active):
        color=ACCENT[i]
        overlay=item['overlay']
        y=67+35*i
        current=item['state']
        cv2.circle(canvas,(27,y-4),4,color,-1,cv2.LINE_AA)
        _text(canvas,f"{identity}   {current}    {overlay.get('clock_stage','')}",(39,y),.40,color)
        details=WAIT.get(current,'')
        if overlay.get('intent'):
            details=f"{overlay['intent']}  {overlay['target_eta_s']:.1f}s  |  {details}"
        _text(canvas,details,(39,y+17),.36,MUTED)
    if not active:
        _text(canvas,'Flow policy telemetry unavailable',(23,78),.43,MUTED)
    for link in LINKS:
        cv2.polylines(canvas,[np.array(link)],False,(64,85,110),1,cv2.LINE_AA)
        cv2.arrowedLine(canvas,link[-2],link[-1],(64,85,110),1,cv2.LINE_AA,tipLength=.18)
    for key,node in NODES.items():
        x,y,w,h=node.rect
        current=[i for i,(_,_,obj) in enumerate(active) if INDEX.get(obj['state'])==key]
        color=ACCENT[current[0]] if current else (55,75,98)
        cv2.rectangle(canvas,(x,y),(x+w,y+h),(31,61,69) if current else (21,33,52),-1)
        cv2.rectangle(canvas,(x,y),(x+w,y+h),color,2 if current else 1,cv2.LINE_AA)
        _text(canvas,node.label,(x+10,y+23),.43,INK if current else MUTED)
        for j,i in enumerate(current):
            cv2.circle(canvas,(x+w-12-10*j,y+18),3,ACCENT[i],-1,cv2.LINE_AA)
    _text(canvas,'HIGHLIGHT FOLLOWS 10 Hz CONTROL',(23,718),.39,MUTED)
    return canvas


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
        color='#7fddd2' if name in ('search','approach','push') else '#6e88a8'
        buf.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="7" fill="#1d3046" stroke="{color}"/>')
        txt(x+10,y+23,node.chinese,13,weight=600)
    txt(39,200,'动作结束',9,'#add1de')
    txt(35,261,'找到候选棋',9,'#add1de')
    txt(32,331,'场内棋',9,'#add1de')
    txt(249,332,'对方区内',9,'#add1de')
    txt(183,454,'己方棋 → 回家',9,'#add1de')
    txt(240,399,'摆位完成',9,'#add1de')
    buf.append('</g>')
    txt(510,152,'按时间调整选棋',24,weight=630)
    for i,(time,name,detail) in enumerate(STAGES):
        y=174+114*i
        buf.append(f'<rect x="510" y="{y}" width="598" height="99" rx="12" fill="#192b42" stroke="#374f6a"/>')
        txt(530,y+27,time,13,'#75e1cc',650)
        txt(530,y+54,name,20,weight=650)
        txt(530,y+78,detail,15,'#b6c9e0')
    txt(510,563,'判断依据',23,weight=630)
    for i,line in enumerate(('己方得分区内的棋从候选中排除。','侧推对手棋出区后，后撤并继续搜索。','正在推送或撤退时，等本轮动作结束再按新阶段选棋。','录像按控制状态高亮。车载图像按相机采样率更新。')):
        y=599+i*37
        buf.append(f'<circle cx="515" cy="{y-5}" r="3" fill="#75e1cc"/>')
        txt(530,y,line,16,'#b6c9e0')
    buf.append('</g></svg>')
    Path(path).write_text('\n'.join(buf)+'\n')

if __name__ == '__main__':
    write_svg(sys.argv[1])

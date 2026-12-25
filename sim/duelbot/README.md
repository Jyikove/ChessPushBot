# MuJoCo 双车策略

标准流程图策略在 [planning/flow_policy.py](planning/flow_policy.py)，由 `sim/policies/flow_chess.py` 加载。融合策略在 [planning/policy.py](planning/policy.py)，由 `sim/policies/behind_pile.py` 加载。树莓派实车入口见 [实车脚本](../../scripts/README.md)。

| 层 | 文件 | 职责 |
|---|---|---|
| 输入 | `sim/runtime/duel_worker.py` | 传入车载图像与相对开局航向，移除轮行程和绝对位置 |
| 感知 | `perception/vision.py` | 棋子位置、对手推板、得分区线与墙脚检测 |
| 建模 | `modeling/observations.py` | 当前帧内棋子与得分区相对车体的观测 |
| 决策 | `decision/routes.py` | 根据棋子相对位置和得分区归属选择目标 |
| 规划 | `planning/policy.py` | 视觉接近、按航向回转、找门送分、侧切扫门及离场 |
| 执行 | `execution/drive.py` | 把车体速度指令换算为仿真四轮 PWM |

`settings.py` 保存策略常量。相机和模型使用 `sim/resources/` 中的资产。比赛命令和观测协议见 [双车仿真](../duel.md)。

```sh
python sim/duel.py --seed 77 --swap --video
```

入口 `sim/policies/behind_pile.py` 加载融合策略。它只使用策略协议提供的车载观测。融合策略尚未通过完整实车验证。

当前版本只保留航向作为车身姿态输入。相机标定投影给出目标相对车体前方和左侧距离，始终来自当前帧，策略不积分车身位移，也不维护场地坐标。时间用于搜索换角、受阻让行及阶段退出。开局采用视觉接近并回转送分流程。

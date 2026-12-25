# ChessPushBot

基于 RASPBOT V2 和树莓派 5 的视觉自主推棋项目，目标是在竞赛场地内识别、收集并推送棋子进入得分区。

## 当前算法入口

实车控制台和 MuJoCo 收棋策略共用 [FlowPolicy](sim/duelbot/planning/flow_policy.py)。策略用开局相对航向和车载图像判断运动方向，不累计车身 XY 坐标。实车端另有超声波测距、四轮标定和回推航向 PID。

| 用途 | 入口 | 说明 |
| --- | --- | --- |
| 实车控制台 | [Mac](scripts/mac_console.py) → [树莓派](scripts/chessbot/console_pi.py) → [策略适配](scripts/chessbot/console_flow.py) | SSH 传输控制指令、视频和遥测。[部署与操作](scripts/README.md#mac-实车控制台) |
| 单车收棋 | [sim/solo.py](sim/solo.py) | 中央区或全场摆棋，按终场落地及边界条件计分 |
| 双车对抗 | [sim/duel.py](sim/duel.py) | 两方独立运行策略，使用 [collection_chess.py](sim/policies/collection_chess.py) 复现收棋配置。[仿真命令](sim/README.md) |
| 终端独立模式 | [scripts/main.py](scripts/main.py) | test、run、record-run 使用 [反应式策略](scripts/chessbot/policy.py)，与控制台 Start 分开维护 |

共享网络位于 [sim/resources/field](sim/resources/field)。416 × 320 输入一次推理得到棋子检测框、区域分类和墙地交线。分值模型供对照实验使用，控制台不按分值或阵营选棋。

[分步扫描](sim/duelbot/planning/scan.py) → [巡逻](sim/duelbot/planning/patrol.py)与[目标关联](sim/duelbot/perception/target_track.py) → [绕棋](sim/duelbot/planning/orbit.py) → [停车观察与回推纠偏](sim/duelbot/planning/push_observation.py)。[异常检测与恢复](docs/异常机制.md)贯穿各阶段。

## 目录

```text
ChessPushBot/
├── README.md
├── AGENTS.md
├── docs/               # 项目与接口文档
├── sim/                # MuJoCo 仿真，双车策略位于 sim/duelbot/
├── assets/
│   ├── field/          # 场地模型、纹理与尺寸
│   ├── robot/          # 小车原厂 STEP 与仿真视觉网格
│   ├── pusher/         # 三段圆弧推板、建模源码与打印文件
│   ├── imu_mount/      # IMU 转接板、建模源码与打印文件
│   ├── chess/          # 带实体文字的棋子及碰撞模型
│   └── manifests/      # 文件清单与校验值
├── scripts/            # 树莓派实车程序与配置
│   ├── main.py
│   ├── bin/chess       # 终端命令
│   ├── config/
│   ├── chessbot/       # 实车输入、感知、建模、决策、运动规划、执行
│   └── tests/          # 实车离线回归测试
└── data/               # 本地原始数据，不提交
```

空目录由 `.gitkeep` 保留；`.gitignore` 排除本地数据和配置。


## 场地坐标规划对照方案

实车反应式推棋使用相机、相对开局的 IMU 航向和加速度。它在车体坐标系里找棋、回程、对准入口并推送，见[实车脚本说明](scripts/README.md)。下面记录需要场地坐标的整体算法设计。

```text
车载相机图像 + IMU 角速度、加速度
    ↓ 输入层：采集数据与时间戳
    ↓ 感知层：YOLO 棋子检测 + VIO 自车定位
    ↓ 建模层：坐标映射 + 世界模型
    ↓ 决策层：寻棋 / 选择目标 / 推棋 / 恢复
    ↓ 运动规划层：绕后、对准与推送路径
    ↓ 执行层：路径跟踪 → 四路电机 PWM
小车运动、棋子移动 → 相机与 IMU 重新采样
```

| 层级 | 处理逻辑与输出 |
| --- | --- |
| 输入层 | 采集车载图像、IMU 角速度与加速度，保留各自时间戳，供感知层对齐。 |
| 感知层 | YOLO 从图像输出棋子检测框；<br />VIO 结合图像与 IMU 估计自车平面位姿 `x、y、theta` |
| 建模层 | 把检测框映射为棋子场地坐标；<br />世界模型维护棋子位置 |
| 决策层 | 根据世界模型和当前的位姿，输出本轮推棋的有序棋子序列和最终得分区位置 |
| 运动规划层 | 接受决策层的决策，对决策层的路径针对真实情况做优化，防止已经进入的棋子被碰出、<br />路径上的棋子捕获失效等问题 |
| 执行层 | 接受运动规划层的规划<br />经麦轮控制生成四路电机 PWM；处理命令限幅、数据超时和停止。 |

### 层间接口约定

各层只通过带时间戳的结构化数据连接。输入层不解释图像或惯性数据，感知层不维护棋子地图，建模层不决定收棋顺序，决策层不直接生成电机 PWM。运动规划层可以改变决策层给出的实际行驶路径和动作顺序，但不能把未在世界模型中的棋子加入决策结果。执行层只接收运动规划层的可执行指令，并反馈命令执行状态。

| 接口 | 输入 | 输出 |
| --- | --- | --- |
| 输入 → 感知 | 图像、角速度、加速度及各自采集时间戳 | 对齐后的传感器数据 |
| 感知 → 建模 | YOLO 检测框、`x、y、theta` 及估计时间戳 | 带场地坐标参考的观测 |
| 建模 → 决策 | 当前位姿、棋子世界模型、得分区占用估计 | 有序棋子序列、最终得分区位置 |
| 决策 → 运动规划 | 有序棋子序列、目标得分区、当前位姿 | 可执行的收棋、对准、推送、后撤路径 |
| 运动规划 → 执行 | 带阶段和时限的运动指令 | 四路 PWM、限幅/停止状态 |

四路输出按电机编号 0、1、2、3 排列，整数范围为 `[-255, 255]`；正负表示方向，绝对值表示驱动强度，停止命令为 `[0, 0, 0, 0]`。仿真与实车应使用同一套动作定义。

VIO 局部里程计需要完成场地对齐后才能作为场地绝对位姿使用。仿真阶段可提供理想自车位姿，棋子的真实位置、接触状态和评分只供评测使用，决策模块从允许的图像与自车位姿获取信息。

### 与当前控制台的区别

坐标规划实验由 `sim/run.py` 运行，使用理想自车位姿。控制台和收棋仿真仅使用相对航向，实车 VIO 原型未接入推棋闭环。

## 获取与使用

```sh
git clone https://github.com/Jyikove/ChessPushBot.git
cd ChessPushBot
```

模型文件直接保存在 Git 中，无需额外下载或 Git LFS。STEP 可用 CAD 软件打开，STL 可导入切片软件，GLB 可用于三维预览。运行仿真及设置实时四视图、背景和灯光，见[仿真说明](sim/README.md)。仿真默认使用原 NCNN 权重，实拍微调 PyTorch 权重位于 `artifacts/real-yolo26/best.pt`。

| 资产 | 入口 | 单位及说明 |
| --- | --- | --- |
| 小车 | `assets/robot/raspbot.step` | 原厂 STEP，毫米；存在原始几何导入问题，仿真网格为外形近似 |
| 小车仿真网格 | `assets/robot/simulation.json` | OBJ 为米；配置记录装配坐标变换、推板碰撞分块及简化假设 |
| 车底一体围栏 | `assets/robot/one_piece_guard.stl` | 215 × 179 × 20 mm，替换仿真车体的原电池仓盖。配置恢复车体安装坐标，侧裙、后挡和连接件使用独立碰撞体，名义离地 4.5 mm |
| 场地 | `assets/field/field.obj`、`field.png`、`field.json` | 3×2 米；纹理与 OBJ 的 UV 配合使用，渲染器需显式绑定纹理 |
| 推板 | `assets/pusher/pusher.step`、`pusher.stl` | mm；宽 290、两侧内弧直径 67（单侧圆心角 110.63°）、中弧深约 14.69、壁厚 4.35、离地 3；孔距 19、孔径 3，孔周保留 1；OBJ 为仿真车体坐标的米制网格 |
| IMU 转接板 | `assets/imu_mount/imu_mount.step`、`imu_mount.stl` | 毫米；板厚 2、固定孔距 49×58、支座外径 6；搭配 14 mm 铜柱 |
| 棋子 | `assets/chess/chess.json` | 14 种棋面、按数量组成 32 枚；直径 67 mm、厚 17 mm，黑底红字与白字各 16 枚；STEP/STL 毫米、GLB 场景变换后为米 |

棋子按 2026-11-17 组委会区赛参考细则建模，双面同字同色。碰撞模型是直径 67 mm、厚 17 mm 的圆柱；质量与摩擦未实测。详细参数和重建方法见[棋子模型说明](assets/chess/README.md)。新版场地的球门、发车区和摆棋区按区赛图纸建模，具体坐标见 `field.json`。历史实验使用的判分方式不能视为正式比赛成绩。

原厂车体来自 Yahboom RASPBOT V2 资料。棋面字形与装饰从组委会附件重建，实物印刷尚待核对。

推板模型更新后，运行 `python assets/pusher/build_simulation.py` 同步仿真外观和圆弧碰撞分块（需 NumPy、trimesh），再运行 `python assets/pusher/render_preview.py --label-font /absolute/path/to/CJK-font.ttc` 更新预览和资产清单。安装孔及局部减薄在碰撞模型中填实。

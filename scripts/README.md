# 树莓派实车推棋

`bin/chess` 调用 `main.py`，读取 `config/` 下的 JSON，实车各层实现在 `chessbot/`。相机和串口 IMU 各自发布最新观测，主循环按相机帧更新反应式推棋策略，再将车体速度交给四轮驱动层。双车仿真策略见 [sim/duelbot](../sim/duelbot/README.md)。

```text
scripts/
├── bin/chess     终端命令
├── main.py       实车主程序
├── mac_console.py、mac_console.html  Mac 控制台
├── chessbot/     实车模块，所有 Python 文件同一层
│   ├── console_pi.py、console_flow.py、console_vision.py、console_wire.py
│   ├── camera.py、imu.py、ultrasonic.py
│   ├── yolo.py、vision.py
│   ├── targets.py、policy.py
│   ├── drive.py、motor.py
│   └── runtime.py 等
├── config/       树莓派部署、相机和策略配置
└── tests/        无需设备的实车回归测试
```

| 模块 | 作用 |
| --- | --- |
| [`camera.py`](chessbot/camera.py)、[`imu.py`](chessbot/imu.py) | 相机与 IMU 独立采集，使用主机单调时钟记录接收时间 |
| [`yolo.py`](chessbot/yolo.py)、[`vision.py`](chessbot/vision.py)、`box_tracking.py` | 416×320 NCNN 棋子推理、跟踪和场地特征识别 |
| `imu_heading.py`、`observations.py` | 航向估计及跨层观测结构 |
| [`targets.py`](chessbot/targets.py) | 选择去程与回程的可见棋子 |
| [`policy.py`](chessbot/policy.py) | 推棋状态机、车体速度与航向闭环 |
| [`drive.py`](chessbot/drive.py)、[`motor.py`](chessbot/motor.py) | 四轮补偿、PWM 限幅、I²C 下发与指令超时 |
| `runtime.py`、`watchdog.py` | 校验观测有效期、运行控制周期、报告状态或动作超时 |
| `preview.py`、`recorder.py`、`test_mode.py` | 预览、录像和无电机测试 |

## 部署

在树莓派准备含 OpenCV、NumPy、NCNN、Pygame、pyserial、smbus 的 Python 环境。另备实车 416×320 NCNN 模型目录（`model.ncnn.param`、`model.ncnn.bin`）和实车四轮标定文件。运动指令需要有权限访问 I²C 总线，相机和串口同样需要设备权限。避免和其它脚本同时占用硬件。

从仓库根目录执行：

```sh
cp -n scripts/config/pi.example.json scripts/config/pi.local.json
mkdir -p "$HOME/.local/bin"
ln -s "$PWD/scripts/bin/chess" "$HOME/.local/bin/chess"
```

将 `$HOME/.local/bin` 加入 PATH。已有 `chess` 命令时，先用 `command -v chess` 和 `readlink` 确认它指向当前仓库。编辑 `scripts/config/pi.local.json`，把 `python`、`model_dir`、`wheel_profile` 指向设备上现有的 Python 环境、实车微调模型和四方向已确认的标定文件。路径支持 `~`，相对路径以 `scripts/` 为基准。默认相机为 `/dev/video0`，串口按 `imu_device` 配置。相机内外参由 `camera_profile` 指定，附带初值对应 pan 77、tilt 0，现场需要复核。机器配置、标定结果、运行日志与录像留在本机。

```sh
chess test
chess run
chess record-run
```

- `chess test` 显示实时检测、状态和航向。按 X 可跳过当前状态，此模式禁用脱困和电机输出。
- `chess run` 按状态机驱动车辆，通过运行日志查看状态。
- `chess record-run` 运行相同控制，同时保存带检测叠图的车载 MP4。

三个模式都可在启动终端按 Ctrl+C 退出。测试窗口也支持 Ctrl+C。运动模式会按配置在完成一轮、超时或故障时停止。默认日志目录为 `~/.local/state/chessbot/runs/`。初次启动先用 test 检查图像、航向和场地识别，车体在 IMU 初始化时需保持静止。

可从仓库根目录运行 `python3 -m unittest discover -s scripts/tests` 检查锁棋、回程总时限和异常报告接口。

## 异常检测

`config/exception_detection.json` 的 `reactive` 用于实车入口，`flow` 用于 MuJoCo 流程图策略。每项配置为「最长停留秒数、等待的退出事件」，当前数值是待验证的初值。异常线程只接收状态进入事件，用实车单调时钟或仿真秒数计时。状态超时报告 `STATE_TIMEOUT`，动作跨子状态累计超时报 `ACTION_TIMEOUT`。报告包含实例 ID、等待事件、起始时间、截止时间和报告时间，原因保留为未知。

实车三个模式将报告写入各自运行目录的 `exceptions.jsonl`，仿真报告按场地方位写入 `controls.jsonl` 的 `exceptions` 字段。线程把报告放入队列，控制循环恢复运行后即可读取。现有策略继续按原逻辑执行。

## 坐标与时间

相机原始图像为 640×480，YOLO 输入为 416×320。观测框归一化为图像宽高的比例，目标与入口距离为车体坐标系的米。航向以开局为 0，逆时针为正，使用弧度。传感器消息时间是单调时钟接收秒数。

得分区入口和围栏边线以车体坐标系地面投影拟合，距离使用米，前向 X 为正、左向 Y 为正。画面线段和标记使用归一化坐标，继承当前相机帧的时间戳。回程横移依据已确认的得分区入口或侧围栏观测。

进入入口对准后停止补棋。已对准且最近一帧入口在 0.33 m 内时，0.30 秒内丢线可衔接推棋。没有可靠的近距观测时原地等待识别恢复，等满 0.30 秒则撤退。推棋由 IMU 受阻信号结束，5 秒仍未收到受阻信号也转入撤退。这三个值可在 `score_entry` 中配置。

运动规划输出依次为前向速度、左向速度、逆时针角速度，单位为 m/s、m/s、rad/s。执行层按左前、左后、右前、右后输出有符号整数 PWM，适用四轮标定文件的上限。PWM 对速度的比例与转向臂保留为配置初值，实车连续速度映射需验证。

## Mac 远程回显

树莓派完成本地感知和控车，Mac 负责叠图和显示。回显走独立只读连接。每条消息配对同一次控制循环的原始相机图、开局相对航向、实际状态与检测，发送帧率上限约 5 FPS，排队深度为一帧。画面取到原生 MJPEG 时直接转发，否则仅在 Mac 取图时由后台线程编码干净图像。窗口会标出图像来源和帧龄。车载控制使用自己的传感器时钟，传输等待和 Mac 推理不参与控制。

在树莓派上启动无电机调试：

```sh
chess test --debug-stream 8765
```

在 Mac 上另开终端建立 SSH 转发，替换为实车 SSH 地址：

```sh
ssh -N -L 8765:127.0.0.1:8765 pi@车的IP
```

在 Mac 上从本仓库运行，Python 需要 NumPy 和带窗口支持的 OpenCV：

```sh
python3 scripts/debug_view.py
```

默认画出树莓派该帧的实际检测框。要在 Mac 上独立重算视觉结果，额外安装 NCNN，并提供同一版 NCNN 模型和运行配置：

```sh
python3 scripts/debug_view.py --model /path/to/ncnn-model --precision fp32
```

`--policy` 和 `--camera-profile` 可指定实车配置，`--precision` 可与实车对齐。重算窗口的检测、围栏线和入口来自 Mac，状态与航向仍来自树莓派。丢帧、追踪历史、精度和 JPEG 回退可能带来差异。退出 Mac 窗口不会终止车端程序，车端用 Ctrl+C 停止。准备好实车运行条件后，`chess run --debug-stream 8765` 可在行驶时开启同一路回显。

## Mac 实车控制台

**控制路径。** 浏览器连接 Mac 本机服务。树莓派的 `console_pi.py` 管理操作权限与电机输出，`console_flow.py` 把传感器观测送入共享状态机。Start 以当前方向为零点。陀螺仪按接收间隔做梯形积分，磁航向离开零点超过 1° 持续 0.2 秒后，下一次回到 ±0.25° 内才校正。

**回推控制。** 两个向前推送状态每 1.5 秒停 0.3 秒。多帧入口或方位观测一致时修正横移，观测不足就沿用基本控制。超声波通道可用、无回波或有效距离不超过 170 mm，且棋子与墙面合计占比超过 50%、棋子占比不超过 40% 时，正在前推或为前推停车观察的小车转入后撤。

实车底盘 `PushHeading` 使用 IMU 时间戳积分，Ki 为 1.2，积分输出限幅 ±0.16 rad/s。误差不超过 3° 时维持设定巡航上限，3° 至 8° 逐渐降到该上限的 55%，比例增益最多提高 30%。超过 8° 时暂时只转向，误差回到 5° 内再推进。观察停车不累计积分。该逻辑仅作用于实车控制台的前向回推，不改变手动控制、接近动作或仿真驱动。

Mac 控制台由一条 SSH 会话启动树莓派的 `chess console`，视频和遥测从标准输出回传，控制命令从标准输入送达。树莓派需要保持仓库目录层次，部署这版 `scripts/`、`sim/duelbot/`、`sim/runtime/{core,field_spec,shape_runtime}.py`、`sim/resources/field/` 和 `assets/field/field.json`，配置 `pi.local.json`，并保有原来的设备权限和 NCNN 推理环境。Mac 需要 SSH 密钥登录、浏览器、OpenCV、NumPy 和 NCNN。车端摄像头和串口由这一进程独占。

在 Mac 的仓库根目录启动后，默认浏览器会自动打开本机控制页。可用 `--no-open` 只打印访问地址，或用 `--port` 指定本机端口。网页通过 Mac 的 SSH 会话控制小车，关闭标签页会请求停车，退出服务请用 Quit 或终端 Ctrl+C。若需要，`--remote` 可指定树莓派上 `chess` 的路径，默认使用 `~/.local/bin/chess`。

```sh
python3 scripts/mac_console.py --host pi@车的IP
```

网页 Start 使用与最新仿真共用的 FlowPolicy，启用单车收棋、目标关联、端区失锁重捕和对抗脱困。车端从相机和 IMU 构造观测。相机 RGB 输入来自 640×480 原图，场地与棋子共享图的输入为 416×320。视觉模块只检测棋子位置并分割场地。控制台选择的车队决定自家得分区方向。仿真动作先还原为前向、左向速度（m/s）和逆时针角速度（rad/s），再按实车轮序与标定输出。右上角显示车端上报的策略节点，左下角的 Pi 处理帧率计数仅在自动任务中更新。

Mac 默认独立运行同一套视觉模型，按实际接收到的帧显示检测框和场地分割。显式传入 `--models /path/to/export` 时也只加载共享网络。

网页控制台的高速档由 `console_max_pwm` 设置，默认 100。四轮沿用已标定的比例和方向补偿。轮组需求低于标定满量程的 25% 时保留微调力度，达到 70% 时最快的轮子使用设定上限。开局、搜索前进、离区、后撤和按距离计时的贴边动作按指令增益估算时长。实际路程与用时取决于地面和负载。

- **Wheel calibration** 按当前 PWM 档分别调整 W/A/S/D。点击 **Take over** 后，按住 WASD 平移、K/L 旋转，支持组合键。松键停车，Q 或 Esc 退出。按 WASD 会选中对应方向供调整，草稿立即用于手动驾驶。也可点 **Save for Start** 立即保存该档的四向修正，Start 和手动接管共用。
- 电机只有在自动任务运行或 **Take over** 按住控制键时才能输出非零 PWM。绕棋标定保留目标预览和参数保存。
- **Start** 在树莓派归零相对航向并开始最长 120 秒的推棋任务。**Stop** 停止自动或手动运动。**Reset** 在自动任务停止后可单独归零。
- **自动任务统一速度**适用于所有状态的平移、转向和脱困，默认 100%。手动转向速度仍由手动驾驶与标定使用。
- 树莓派确认 **Start** 后，Mac 覆盖仓库同级的 `console_logs/latest.jsonl`。日志记录锁定目标、状态切换、控制指令、异常和恢复，任务结束后保留到下一次成功启动。
- 参数设置、绕棋标定和四轮标定的有效修改会自动写到树莓派。绕棋和四轮调试在松开运动键后保存。界面确认保存后，断开 Mac 或重启树莓派仍会加载这次保存的值。任务与绕棋参数使用 `chessbot_task_settings.json`，四轮补偿使用轮组标定文件的当前 PWM 档。
- **Pause / Resume**（空格）只用于自动任务。暂停时四轮输出归零，状态机、任务倒计时和异常时限冻结，相机画面与 IMU 航向继续刷新。恢复后用新帧接着运行原状态。连接断开仍会终止任务。
- **Switch** 在空闲时切换红蓝方，并改变实车策略接收的得分区颜色。第一次连接默认为红方。
- **Take over** 接管并终止正在运行的任务。W/S 前后、A/D 左右平移、K/L 左右旋转。松键停车，Q 或再次点击退出接管并回到空闲。失焦会清掉按键。
- **Shot** 保存当前显示帧的相机原图 `raw.jpg` 和 Mac 视觉叠加图 `vision.jpg`。每次拍摄在仓库同级的 `shot/` 下建立独立的时间戳目录。
- **Quit** 发停车退出指令并关闭 SSH。车端收不到新鲜遥测确认时会自行停车。相机和姿态读数均有独立过期检查。

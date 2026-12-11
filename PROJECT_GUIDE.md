# robosim 项目流程指南（术语题注版）

> **基准声明**
> - 本文档基于 WSL 副本 `/home/shaw/Projects/robosim-dev` 的代码快照（2026-12-05）。
> - 代码锚点以 **文件路径 + 类/函数名** 为主，行号为辅（行号随版本漂移）。
> - 本副本相对原始仓库做过 4 处纯仿真适配（见 `RUNBOOK.md`）：`utils/eaik_sdk.py` 恢复 eaik 导入、`envs/env.py` 单位四元数修复、`envs/eval.py` fake_model 返回 torch tensor、新增 `stubs/` 与仿真脚本。
> - 术语一律采用机器人/具身智能领域标准表述（中英对照），首次出现处链接到 [附录 A 术语表](#glossary)；代码中的变量名仅作为锚点标注，不作为术语使用。
> - 图表使用 Mermaid 代码块，由渲染器自动布局。VS Code 需安装 *Markdown Preview Mermaid Support* 扩展；Typora / GitHub 原生渲染。公式用纯文本代码块书写，不依赖数学渲染插件。

---

## 目录

1. [项目总览与系统架构](#ch1)
2. [核心数据协议：状态/动作空间与旋转表示](#ch2)
3. [链路一：遥操作控制环](#ch3)
4. [链路二：实时通信层](#ch4)
5. [链路三：运动学求解](#ch5)
6. [链路四：数据采集与落盘](#ch6)
7. [链路五：模型评测闭环](#ch7)
8. [链路六：MuJoCo 纯仿真](#ch8)
9. [全生命周期：启动顺序、进程拓扑与退出](#ch9)
10. [快速上手实操](#ch10)
11. [避坑与代码坏味道清单](#ch11)
12. [历史脚本分类索引](#ch12)
- [附录 A：术语表](#glossary)
- [附录 B：端口与话题速查](#ports)

**推荐阅读顺序**：1 → 2 → 3 → 4 → 6 → 7 → 5 → 8 → 9 → 10。先懂数据格式和主循环，再回头看通信与求解细节，最后上手实操。

---

<a id="ch1"></a>
## 1. 项目总览与系统架构

### 1.1 项目定位

robosim 是一套面向双臂/人形机器人的**遥操作（teleoperation）[G01](#g01)数据采集与模仿学习（imitation learning）[G02](#g02)评测系统**，围绕三条流水线组织：

1. **示教采集**：操作员佩戴 VR 设备遥操作机械臂完成任务，系统同步记录相机图像、机器人状态与控制指令，落盘为 LeRobot 标准数据集 [G30](#g30)。
2. **模型评测**：训练好的 VLA 模型 [G03](#g03) 接收观测、输出动作序列，经同一套通信层反向控制机器人，验证任务成功率。
3. **纯仿真验证**：在 MuJoCo [G34](#g34) 中构建虚拟机器人，不依赖真机与 VR 硬件即可验证控制逻辑与数据管线。

训练代码不在本仓库；本仓库覆盖"采集 → 数据 → 评测 → 仿真"全链路。

### 1.2 系统架构总览

```mermaid
flowchart LR
    subgraph OP["操作员侧"]
        VR["VR 设备 (PICO)<br/>xrobotoolkit_sdk"]
    end
    subgraph HOST["控制主机 (本仓库进程)"]
        TELEOP["遥操作主循环<br/>teleop/teleop.py"]
        IK["逆运动学求解器<br/>IK/mink_IK.py"]
        ROBOT["机器人通信封装<br/>robot/robot.py"]
        CAM["ROS2 相机管理<br/>teleop/ros_camera_manager.py"]
        SAVER["数据落盘<br/>utils/data_saver.py"]
        EVAL["评测循环<br/>test_real/eval_v1.py 等"]
        MON["模型通信客户端<br/>model/model_cli.py"]
        WEB["Web 控制台<br/>teleop/web_app.py"]
    end
    subgraph ROBOT_SIDE["机器人侧 (192.168.2.100)"]
        CTRL["机器人控制器<br/>ROUTER :8848/:8849"]
        STATE["状态发布<br/>PUB :5555/:5565"]
        BASE["底盘/腰部<br/>ROS2 话题"]
    end
    subgraph MODEL_SIDE["模型侧"]
        VLA["VLA 推理服务<br/>tests/test_serve2.py"]
        SIG["信号控制器<br/>controller/model_signal_ctl.py"]
    end
    VR -->|"全身关节位姿"| TELEOP
    TELEOP -->|"末端目标位姿"| IK
    IK -->|"关节角/可达位姿"| TELEOP
    TELEOP -->|"控制指令"| ROBOT
    ROBOT -->|"DEALER"| CTRL
    STATE -->|"SUB"| ROBOT
    BASE -->|"SUB"| ROBOT
    CAM -->|"压缩图像话题"| TELEOP
    CAM -->|"压缩图像话题"| EVAL
    TELEOP -->|"帧数据"| SAVER
    EVAL -->|"观测 PUSH"| MON
    MON -->|"PULL"| VLA
    VLA -->|"动作 PUB"| MON
    MON -->|"最新动作"| EVAL
    EVAL -->|"控制指令"| ROBOT
    SIG -->|"ROS2 start/stop"| EVAL
    WEB -.->|"PID/进度文件"| TELEOP
```

**读图指引**：左→右是控制流方向。操作员意图经遥操作主循环、IK 求解后由通信封装下发到机器人；相机与状态汇聚成帧数据落盘；评测时模型替代操作员成为指令来源，走同一条下发通路。

### 1.3 目录职责

```text
robosim-dev/
├── teleop/        遥操作主循环、Web 控制台、录制池、评测/回放 worker
├── robot/         真机通信封装（控制下发 + 状态订阅）
├── IK/            运动学求解器（mink 微分 IK + 基类/注册表）
├── camera/        相机抽象与 ROS2/ZMQ 相机实现
├── model/         模型推理通信客户端（ModelMonitor）
├── controller/    VR 读取、VLA 信号控制器、评测控制器骨架
├── envs/          MuJoCo 仿真环境与并行仿真管理器
├── assets/        机器人模型资产（MJCF/URDF/网格）、样例数据
├── config/        全局常量（IP、端口、机型）
├── utils/         数学工具、数据落盘、相机驱动、数据清洗脚本
├── test_real/     真机实验与评测版本演进（v2→v9）、mock 服务
├── tests/         单元测试与硬件调试脚本
├── scripts/       启动脚本与本副本的仿真冒烟脚本
├── stubs/         VR SDK 替身（仅本副本，纯仿真用）
└── RUNBOOK.md     本副本纯仿真运行说明
```

| 目录 | 一句话职责 | 关键文件 |
|---|---|---|
| `teleop/` | 遥操作大本营与进程协调 | `teleop.py`、`recording_pool.py`、`web_app.py` |
| `robot/` | 控制指令下发 + 状态订阅 | `robot.py`、`state_subscriber.py` |
| `IK/` | 位姿 ↔ 关节角翻译 | `mink_IK.py` |
| `model/` | 与推理服务的观测/动作交换 | `model_cli.py` |
| `envs/` | 虚拟机器人 + 并行仿真 | `env.py`、`eval.py` |
| `utils/` | 落盘、数学、数据清洗 | `data_saver.py`、`action_delta.py`、`teleop_utils.py` |

---

<a id="ch2"></a>
## 2. 核心数据协议：状态/动作空间与旋转表示

全项目的 state（状态）、control（控制目标）、action（动作）共用一套 **24 维向量协议**。读懂这张表，半数代码就通了。

### 2.1 24 维状态/动作空间

| 下标 | 字段名 | 含义 | 来源 |
|---|---|---|---|
| 0–2 | `base_x/y/z` | 底盘位置 | 底盘里程计 [G37](#g37)（ROS2） |
| 3 | `base_pitch` | 底盘朝向角 | 同上（命名注意：订阅器注释称 yaw，见 [避坑 #12](#ch11)） |
| 4 | `waist_height` | 腰部升降高度 | 腰部状态（ROS2） |
| 5 | `waist_roll` | 腰部侧倾角 | 同上 |
| 6–7 | `head_rx/rz` | **头部两关节电机** | 臂驱动板上报 |
| 8–10 | `r_x/y/z` | 右手末端位置 [G07](#g07)[G08](#g08) | 右臂驱动板笛卡尔位姿 |
| 11–14 | `r_qw/qx/qy/qz` | 右手末端姿态（四元数 [G09](#g09)，wxyz 序） | 同上 |
| 15 | `r_finger` | 右夹爪开度指令（0~1） | 右臂第 7 电机 |
| 16–18 | `l_x/y/z` | 左手末端位置 | 左臂驱动板 |
| 19–22 | `l_qw/qx/qy/qz` | 左手末端姿态 | 同上 |
| 23 | `l_finger` | 左夹爪开度指令 | 左臂第 7 电机 |

> **易错提醒**：下标 6/7 是**头部**电机，腰部在 4/5。`teleop.py` 主循环对 `control[6]/[7]` 做 ±45° 限幅，限制的是头部摆角；桌面机型（无腰部/头部自由度）将其固定为 `0.8 / 0.0`。
> 代码锚点：`robot/robot.py · Robot.get_state`、`utils/data_saver.py · LIBERO_FEATURES_6D`。

三个向量的语义区别（**这是模仿学习的数据契约**）：

- **state**：机器人**实际**状态（订阅回来的最新值）。
- **control**：本周期**期望到达**的目标（遥操作时来自 VR，评测时来自模型）。
- **action**：`control` 与 `state` 之差，即**增量动作（delta action）[G11](#g11)**——模型真正学习的标签。

### 2.2 四元数与 6D 旋转表示

- **通信与几何计算用四元数 [G09](#g09)**（4 维，wxyz 序）。
- **喂给模型前统一转 6D 旋转表示 [G10](#g10)**（6 维，旋转矩阵前两列）：四元数存在 `q` 与 `-q` 等价的双值性，神经网络回归时目标不连续；6D 表示连续无歧义（Zhou et al., *On the Continuity of Rotation Representations in Neural Networks*, 2019）。转换后向量从 24 维变 28 维（两个夹爪位于下标 17、27）。
- 代码锚点：`utils/action_delta.py · origin2rot6d / rot6d2origin`。

### 2.3 增量动作的数学

旋转不可线性加减，必须用旋转组合：

```text
位置增量:   Δp = p_t − p_{t−1}
旋转增量:   R_Δ = R_t · R_{t−1}⁻¹        (相对旋转，四元数乘法实现)
动作应用:   p_target = p_prev + Δp
            R_target = R_Δ · R_prev
```

代码锚点：`utils/action_delta.py · compute_action / apply_action_to_state / quat_delta_log`。

> **面试深挖点**
> - 为什么 action 定义为"目标减当前"而不是"下一帧减上一帧"？（模型学的是纠偏映射，且与执行延迟解耦）
> - 四元数双值性为什么伤害回归学习？6D 表示如何消除？
> - 旋转增量为什么用乘法而不是减法？

---

<a id="ch3"></a>
## 3. 链路一：遥操作控制环

主入口 `teleop/teleop.py · main`。控制频率 `CONTROL_FREQ = 10` Hz（决策环），指令下发环 200 Hz（见[链路二](#ch4)），两者**异步解耦**——决策环慢慢算，下发环快速喂，机器人收到平滑密集的指令流。

### 3.1 单次迭代流程

```mermaid
flowchart TD
    A["读取 VR 全身关节位姿<br/>xrt.get_body_joints_pose"] --> B["手部姿态转腰部坐标系<br/>hand_relative_to_waist"]
    B --> C["夹爪速率控制<br/>扳机/握持键 → 开度变化速率"]
    C --> D["IK 求解关节角<br/>inverse_kinematics_from_xyz_wxyz"]
    D --> E["FK 回代得可达位姿<br/>forward_kinematics_xyz_quat"]
    E --> F{"控制模式?"}
    F -->|relative| G["离合基准重映射<br/>compute_action + apply_action_to_state"]
    F -->|absolute| H["直接使用目标位姿"]
    G --> I["头部关节限幅 ±45°"]
    H --> I
    I --> J["send_body_control 入队"]
    J --> K{"录制中?"}
    K -->|是| L["取 ROS 图像 + 算 delta action<br/>构建帧 → frames 列表"]
    K -->|否| M["仅计算 action"]
    L --> N["按键状态机处理<br/>A/Y/B/X"]
    M --> N
    N --> O["sleep_to_period 补足 0.1s"]
    O --> A
```

### 3.2 进程交互时序

```mermaid
sequenceDiagram
    participant VR as VR 设备
    participant T as teleop 主循环
    participant IK as IK 求解器
    participant R as Robot 封装
    participant RB as 真机控制器
    VR->>T: 全身关节位姿 (24 关节)
    T->>T: 手相对腰变换 + 夹爪速率控制
    T->>IK: 末端目标位姿 (xyz + wxyz)
    IK-->>T: 关节角 → FK 回代可达位姿
    T->>R: send_body_control(24 维 control)
    R->>RB: ZMQ DEALER 下发 (≤200Hz)
    RB-->>R: PUB 状态 (5555/5565)
    R-->>T: get_state() 最新 24 维 state
    T->>T: 录制帧 = 图像 + state + action + control
```

### 3.3 关键机制详解

**① 手相对腰变换（坐标系对齐）**

VR 返回的是世界坐标下的手部姿态，但操作员会走动、转身。取**手相对于腰部（spine3）的位姿**作为控制信号，人移动而手相对腰不动时机器人不动。随后的换轴矩阵与固定四元数乘法是 VR 坐标系 → 机器人坐标系的标定变换。
代码锚点：`utils/teleop_utils.py · get_action`、`hand_relative_to_waist`。

**② 夹爪速率控制（rate control）[G13](#g13)**

扳机/握持键不直接映射开度，而是映射**开度变化速率**，对时间积分得到开度指令：

```python
# utils/teleop_utils.py · get_action（代码标识符 _gripper_integral 仅为锚点）
get_action._right_gripper_integral += (
    GRIPPER_INTEGRAL_INC_RATE * right_trigger      # 扳机 → 开度增大速率
    - GRIPPER_INTEGRAL_DEC_RATE * right_grip_pressed  # 握持键 → 减小速率
) * dt
right_gripper_cmd = float(np.clip(get_action._right_gripper_integral, 0.0, 1.0))
```

> 术语说明：这是**速率控制**（输入偏转控制输出速度），积分是实现手段。好处是操作细腻、抗手抖；对比**位置控制**（输入直接映射输出位置）。

**③ IK → FK 回代（可达性校验）[G15](#g15)**

```python
# utils/teleop_utils.py · get_action
angles = kinematics.inverse_kinematics_from_xyz_wxyz(目标位置, 目标姿态)[0]  # IK
pose   = kinematics.forward_kinematics_xyz_quat(angles)                      # FK 回代
control_action[8:15] = pose   # 用"机器人实际能到的位姿"替换原始目标
```

人手可能伸到机器人工作空间之外。IK 给出最接近的可达解，FK 回代得到**可达位姿**，存进数据集的目标永远物理可行——这是数据质量的关键设计。

**④ 遥操作离合（clutching）[G14](#g14)**

`TELEOP_CONTROL_MODE=relative` 时，按下 A 的瞬间记录手柄基准与机器人状态基准，之后只跟随**增量**：

```python
# teleop/teleop.py · main
control_delta = compute_action(control, relative_base_control)
control = apply_action_to_state(relative_base_state, control_delta)
```

作用：起始姿势任意，无需人手先精确对齐机器人；相当于遥操作中的"离合"——断开再重设主从映射基准。

**⑤ 按键状态机**

```mermaid
stateDiagram-v2
    state "等待按 A" as Idle
    state "对齐起始位姿 (together)" as Align
    state "实时跟随" as Follow
    state "录制中" as Rec
    state "本条结束待处置" as End
    Idle --> Align: 按 A 并松开
    Align --> Follow: 等待 2s 对齐完成
    Follow --> Rec: 按 A
    Rec --> End: 按 Y
    End --> Idle: 按 A 保存 / 按 B 丢弃
    Idle --> [*]: 按 X 或停止信号
    Follow --> [*]: 停止信号
    Rec --> [*]: 停止信号
```

注意"按 A 后等松手"的防抖设计：避免长按期间程序提前进入跟随阶段导致机器人突动。`together` 指令是**同步趋近目标位姿**的启动命令（慢速点到点），`body_ctl` 才是实时跟随指令。

**⑥ 周期控制**

`sleep_to_period(CONTROL_INTERVAL, start)` 把每圈补足到 0.1 s；超时打警告。已知缺陷：图像计时复用了 `start` 变量导致周期测量偏短（见[避坑 #6](#ch11)）。

> **面试深挖点**
> - 10 Hz 决策 + 200 Hz 下发为什么能共存？队列在中间起什么作用？
> - clutching 解决什么问题？absolute/relative 两模式的数学差异？
> - IK→FK 回代对训练数据分布的影响？
> - 速率控制 vs 位置控制在遥操作中的取舍？

---

<a id="ch4"></a>
## 4. 链路二：实时通信层

核心文件：`robot/robot.py`（`Robot` + `ControlSenderThread`）、`robot/state_subscriber.py`（`ArmStateSubscriber`）。

### 4.1 三条信道

| 信道 | 模式 | 地址 | 内容 |
|---|---|---|---|
| 控制下发 | ZMQ DEALER [G21](#g21) | `tcp://192.168.2.100:8848`（+8849 副通道） | `body_ctl / together / start / back_zero` JSON |
| 双臂状态 | ZMQ SUB [G19](#g19) | `tcp://192.168.2.100:5555 / :5565` | 笛卡尔位姿 + 关节角 JSON |
| 底盘/腰部 | ROS2 话题 [G28](#g28) | `RosRobotBaseSubscriber` | 里程计 + 腰部位姿（仅人形机型） |

ZMQ [G18](#g18) 三种模式的选型逻辑：

- **PUB/SUB**：广播，丢包无感 → 适合高频状态流。
- **REQ/REP**：一问一答 → 仅用于 `send_start_confirmation` 的启动确认。
- **DEALER/ROUTER**：异步双向、带身份牌（`zmq.IDENTITY="teleop"`）→ 控制命令可靠有序下发，机器人端按身份区分指令来源（遥操作 vs 评测）。

方向约定：**连真机时本端 `connect`（机器人是服务端）；仿真/回放时本端 `bind`（自己当服务端）**。同一端口两种角色互斥，这是 replay 与 teleop 不能同时占用 8848 的原因。

### 4.2 发送侧：有界队列 + drop-oldest

```mermaid
flowchart LR
    A["主循环 10Hz<br/>put_control"] --> B["有界队列 maxsize=10<br/>满则丢最旧 drop-oldest"]
    B --> C["ControlSenderThread<br/>发送间隔 5ms (≤200Hz)"]
    C --> D["DEALER socket<br/>SNDHWM=10 / SNDTIMEO=20ms / LINGER=0"]
    D --> E["机器人 ROUTER :8848"]
    D --> F["副通道 :8849"]
```

```python
# robot/robot.py · ControlSenderThread.put_control
try:
    self._queue.put_nowait(body_ctl_msg)
except queue.Full:
    self._queue.get_nowait()      # 丢弃最旧指令
    self._queue.put_nowait(body_ctl_msg)
```

**设计哲学：控制指令的价值随时间衰减，旧指令不是资产是危险品。** 网络恢复后若重放积压旧指令，机器人会重演过期动作。三层保险丝：应用层队列限 10 → ZMQ 发送高水位（HWM）[G23](#g23) 限 10 → 单次发送超时 20 ms 快速失败。`LINGER=0` 保证退出时不等未发完的消息。

注意：200 Hz 是**发送速率上限**而非恒定速率。队列空时线程阻塞等待；评测模式下模型一次吐出一串动作，队列瞬间有货，200 Hz 把动作序列平滑喷给机器人。

### 4.3 接收侧：CONFLATE 最新值语义

```python
# robot/state_subscriber.py · _make_sub_socket
sock.setsockopt(zmq.CONFLATE, 1)   # ZMQ 层只保留最后一条（消息合并）
# 配合 Python 层 deque(maxlen=1) 双保险
```

CONFLATE [G22](#g22) 使订阅端永远只缓存最新一条状态。两个后台线程死循环收包写白板，主循环 `get_latest()` **拿了就走、永不阻塞**——生产与消费彻底解耦。

**两侧哲学对照（实时系统核心观念）**：

- 控制流（发）：drop-oldest [G24](#g24) + 快速失败，怕发出过期指令。
- 状态流（收）：最新值语义 + 永不阻塞，怕读到过期状态。
- 共同原则：**新鲜度 > 完整性**（与后端"消息一条不丢"的思路相反）。

### 4.4 状态拼装

`Robot.get_state` 把左右臂笛卡尔位姿、夹爪电机、底盘/腰部状态拼成 24 维向量。注意 `base_arr[:2] = -base_arr[:2]` 是**坐标系约定对齐**（底盘里程计朝向与控制坐标系相反），属祖传约定，改动前必须查清两侧定义。

> **面试深挖点**
> - DEALER/ROUTER 相比 PUB/SUB 多了什么？身份牌的作用？
> - 为什么丢旧不丢新？三层限流各防什么？
> - CONFLATE 与 deque(maxlen=1) 为什么要双保险？
> - bind/connect 方向在真机与仿真下为何相反？

---

<a id="ch5"></a>
## 5. 链路三：运动学求解

核心文件：`IK/mink_IK.py · MinkIKKinematics`，基于 **mink**（MuJoCo 上的任务式微分逆运动学库）。

### 5.1 概念

- **正运动学（FK）[G06](#g06)**：关节角 → 末端位姿。
- **逆运动学（IK）[G05](#g05)**：末端目标位姿 → 关节角。
- 本实现是**微分逆运动学（differential IK）[G16](#g16)**：不解析求闭式解，而是把"末端位姿误差"写成任务代价，解**二次规划（QP）**得到关节速度增量，按时间步长积分逼近目标。

### 5.2 求解迭代

```mermaid
flowchart TD
    A["输入目标位姿 xyz + wxyz"] --> B["构造 SE3 目标<br/>优先经 mocap body"]
    B --> C["设置末端任务 + 姿态任务目标"]
    C --> D["mink.solve_ik 解 QP<br/>得关节速度 vel"]
    D --> E["configuration.integrate_inplace(vel, dt)"]
    E --> F{"位置误差 ≤ 阈值<br/>且姿态误差 ≤ 阈值?"}
    F -->|否, 未达最大迭代| D
    F -->|是| G["关节限位校验"]
    G -->|通过| H["返回关节角解"]
    G -->|超限| I["返回空列表 (无可行解)"]
```

```python
# IK/mink_IK.py · _converge_ik（核心三行）
vel = mink.solve_ik(self.configuration, self.tasks.values(), dt, self.solver, damping=1e-3)
self.configuration.integrate_inplace(vel, dt)
err = self.end_effector_task.compute_error(self.configuration)
```

关键参数（`teleop/teleop.py · IK_PARAMS`）：

| 参数 | 值 | 含义 |
|---|---|---|
| `position_cost` | 0.5 | 位置任务权重 |
| `orientation_cost` | 0.1 | 姿态任务权重 |
| `lm_damping` | 0.5 | Levenberg–Marquardt 阻尼 [G17](#g17)，抑制奇异位形附近的速度爆炸 |
| `base_link / ee_link` | `base_link / link6` | 运动链基座与末端 |

特点（与解析 IK 对比）：迭代逼近、依赖初值、通常只得一解；`init_joints` 参数仅为接口兼容保留。另有 `utils/eaik_sdk.py` 提供解析法 IK（eaik 库）作为对照/备用。

> **面试深挖点**
> - 微分 IK 为什么用 QP？阻尼项防什么？
> - 数值 IK 与解析 IK 的取舍（多解性、速度、奇异性）？
> - 关节限位校验失败返回空列表，上层怎么处理？

---

<a id="ch6"></a>
## 6. 链路四：数据采集与落盘

核心文件：`utils/recording_utils.py`（帧构建）、`utils/data_saver.py`（LeRobot 封装）、`teleop/recording_pool.py`（后台落盘池）。

### 6.1 一帧数据的构成

`build_frame_data_from_ros_images` 组装：

| 类别 | 字段 | 说明 |
|---|---|---|
| 图像 ×7 | `head_left/right`、`head_depth`、`hand_left/right`、`hand_left/right_depth` | 全部等比补边（letterbox）[G48](#g48) 到 256×256 |
| 向量 ×4 | `observation.state` / `action` / `control` / `control_origin` | 24 维（6D 版 28 维）；`control_origin` 保留 IK 回代前目标供回溯 |
| 标签 ×3 | `is_success` / `is_teleop` / `task` | 末帧标成功；区分人采/模型跑；任务编号 |

图像处理两个要点：

- **深度图伪彩色化 [G47](#g47)**：原始 uint16 毫米深度不能直接进视频编码器，经 min-max 归一化 + JET 色图转 uint8 RGB。**注意这是可视化表示，度量信息已有损**；若训练需真实深度须另存原始张量。
- **缺图补黑**：某路相机无数据时返回全零图，保证帧字段完整、episode 不因缺帧崩溃。

### 6.2 落盘管线

```mermaid
flowchart LR
    A["主循环 frames 列表"] -->|"submit_save 浅拷贝"| B["队列 Queue"]
    B --> C["单 worker 线程<br/>顺序 add_frame"]
    C --> D["save_episode<br/>视频编码 + parquet 写盘"]
    C -->|"进度原子写"| E["recording_tasks.json"]
    E --> F["Web 面板轮询展示"]
    D --> G["LeRobot 数据集目录"]
```

三条并发纪律：

1. **单 worker 顺序写**：LeRobotDataset 内部有缓冲状态，多线程并发 `add_frame` 会互踩，故队列排队、单线程消费。
2. **浅拷贝提交 [G27](#g27)**：`frames_copy = list(frames)` 只复制列表壳，图像数组共享引用；主循环立即清空缓冲，避免深拷贝大图造成控制环卡顿。前提是主循环之后不再修改这些数组。
3. **进度文件当黑板**：任务记录 `queued → running → done/failed` 原子写入 JSON，跨进程不共享内存就用文件通信（与 PID 文件 [G41](#g41) 同一套路）。

```python
# teleop/recording_pool.py · submit_save
frames_copy = list(frames)   # 浅拷贝，避免深拷贝大图卡主线程
self._q.put((job_id, task_id, frames_copy, mark_last_success))
```

### 6.3 磁盘布局（LeRobot 格式）

```text
real_robot_data/data_<时间戳>/
├── meta/
│   ├── info.json      特征表、episode 数、帧数、fps、路径模板
│   └── stats.json     字段统计量（finalize 时计算）
├── data/
│   └── chunk-000/file-000.parquet    每帧向量与标签（列式存储 [G31](#g31)）
└── videos/
    └── <相机名>/chunk-000/file-000.mp4   图像帧（视频编码 [G32](#g32)）
```

分工原则：**视频归视频（压缩图像冗余），张量归 parquet（列式高压缩、按列直读）**。`episode`（回合）[G04](#g04) 是最小归档单位：一次完整尝试从按 A 到按 Y；`finalize()` 写统计量与元数据，不调用则数据集是半成品。

> **面试深挖点**
> - 为什么写盘必须离开控制环？浅拷贝的前提条件是什么？
> - 视频 + parquet 分离存储的收益与代价？
> - 成功标签只标末帧的假设是什么？失败样本怎么补？

---

<a id="ch7"></a>
## 7. 链路五：模型评测闭环

核心文件：`model/model_cli.py · ModelMonitor`（通信客户端）、`test_real/eval_v1.py · RealEnvTester`（评测循环）、`test_real/mock_model_server.py`（假模型）、`controller/model_signal_ctl.py`（ROS2 启停控制）。

### 7.1 评测时序

```mermaid
sequenceDiagram
    participant SIG as 信号控制器 (ROS2)
    participant EV as 评测循环 RealEnvTester
    participant MM as ModelMonitor
    participant MS as VLA 推理服务
    participant RB as 机器人
    SIG->>EV: /phi/algo/vla/control {cmd:start, model_id}
    loop 10Hz 评测环
        EV->>EV: 取 ROS 相机图像 + get_state
        EV->>MM: send_observation (入队)
        MM->>MS: PUSH 观测 (pickle, :8849)
        MS-->>MM: PUB 动作序列 (JSON, :8850, CONFLATE)
        MM-->>EV: get_latest_action (取走即清空)
        EV->>EV: apply_action_to_state 展开目标序列
        EV->>RB: send_body_control 逐目标下发
    end
    EV-->>SIG: /phi/algo/vla/feedback 预测完成
```

### 7.2 通信客户端要点

```python
# model/model_cli.py · _init_sockets
self.obs_sock = self.ctx.socket(zmq.PUSH)      # 观测：PUSH → 服务端 PULL
self.action_sock = self.ctx.socket(zmq.SUB)    # 动作：SUB ← 服务端 PUB
self.action_sock.setsockopt(zmq.CONFLATE, 1)   # 只留最新动作
self.action_sock.setsockopt(zmq.RCVTIMEO, 100)
```

- 观测用 **pickle** 序列化（含 numpy 数组），动作回传用 **JSON**。
- 观测队列 `maxsize=100`，满则丢弃当前观测（保护发送线程）。
- `get_latest_action` **取走即清空**：每个动作序列只消费一次，避免重复执行过期预测。
- 首帧阻塞开关 `EVAL_BLOCK_UNTIL_FIRST_ACTION`：模型未返回前主循环等待，避免无预测时空转。

### 7.3 评测循环要点（eval_v1）

- 10 Hz 控制环，ROS2 相机取图路径与遥操作一致（同一组 `/phi/camera/*` 话题）。
- 模型输出是**动作序列（action chunk）**，mock 服务一次给 32 步；评测端用 `apply_action_to_state` 把增量序列展开成目标序列逐步下发。
- 腰/头维度固定（`FIXED_BODY_WAIST_HEIGHT=0.5` 等），防止模型动作扰动躯干。
- 无 XR 设备时内置 `_XrtStub` 把按键全视为未按下，支持后台批量跑。
- `test_real/test_eval_robot_v2.py → v9.py` 是评测方案的历史演进，**v9 为最新迭代**；`teleop/eval_worker.py` 作为后台进程动态加载 v8/v9，并通过 ZMQ IPC 接收 `pause / stop_and_record / status` 控制。

### 7.4 mock 服务（无硬件联调）

`test_real/mock_model_server.py`：PULL 收观测（8849）→ 模拟 0.3 s 推理延迟 → PUB 发 32 步动作序列（8850）。`IS_TRAIN_DATA=False` 时不加载数据集，纯生成假动作。**这是没有真模型时验证整条评测链路的标配工具。**

### 7.5 信号控制器

`controller/model_signal_ctl.py` 订阅 `/phi/algo/vla/control`（`start/stop/end` + `biz_id/model_id`），驱动 `RealEnvTester` 启停，向 `/phi/algo/vla/feedback` 发完成反馈；复用共享 ROS 节点避免多 spin 线程冲突。启动脚本 `start_signal_ctl.sh` 用 tmux [G42](#g42) 管理生命周期。

> **面试深挖点**
> - 观测 PUSH/PULL、动作 PUB/SUB 的选型理由？为什么动作要 CONFLATE？
> - action chunk 展开执行时如何保证时序与平滑？
> - 取走即清空 vs 保留最新值，两种消费语义各适合什么？

---

<a id="ch8"></a>
## 8. 链路六：MuJoCo 纯仿真

核心文件：`envs/env.py · RobotController / SimEnv`（单环境）、`envs/eval.py · ParallelSimManager`（并行管理）。

### 8.1 单仿真环境

`RobotController` 加载 MJCF [G35](#g35) 场景（`assets/wheel_robot_*/robot_wheel.xml`），初始化 5 路虚拟相机（ground/eye×2/left/right）、运动学求解器、抓取绑定（`RigidBind`）与可选 DataSaver。`viewer_flag / socket_flag` 控制是否弹窗与 ZMQ 推流——**纯后台仿真时两者皆关**。

### 8.2 并行仿真管理器

```mermaid
flowchart TB
    M["主进程 ParallelSimManager"] -->|"action 队列 0 (定向)"| W0["Worker 0<br/>RobotController"]
    M -->|"action 队列 1"| W1["Worker 1<br/>RobotController"]
    M -->|"action 队列 2"| W2["Worker 2<br/>RobotController"]
    W0 -->|"结果队列 (带 env_id)"| M
    W1 -->|结果| M
    W2 -->|结果| M
```

- 每个环境一条**专属 action 队列**（定向下发），共用一条**结果队列**（按 `env_id` 分拣）。
- 消息协议：`None`=退出；`{"reset":True}`=复位；`{"done":True}`=结束；`{"action":...}`=步进。
- `fork` 启动为 Linux 专用（Windows 需改 spawn）。
- `__main__` 演示：3 环境 × 5 步，`fake_model` 返回 torch tensor 动作（旋转增量置单位四元数，避免 scipy 拒绝零四元数）。

### 8.3 本副本的纯仿真适配

| 项 | 说明 |
|---|---|
| VR SDK 替身 [G44](#g44) | `stubs/xrobotoolkit_sdk.py` 经 `.pth` 注入，仅本 venv 生效；调真实设备读数接口会明确报错 |
| 渲染后端 | `MUJOCO_GL=egl`（EGL 离屏渲染 [G43](#g43)，WSL2 GPU 直通已验证） |
| 已验证 | 3 并行环境 × 5 步全链路退出码 0；EGL 出图 `outputs/sim_smoke_ground_cam.png` |
| 未验证 | 数据回放（`assets/test_data` 视频为占位空壳）、真实 VLA 推理（无 checkpoint）、真机/ROS/VR |

> **面试深挖点**
> - 定向队列 + 共享结果队列 vs 每环境双向队列的取舍？
> - 仿真验证与真机之间的 gap（sim-to-real [G36](#g36)）主要来自哪里？

---

<a id="ch9"></a>
## 9. 全生命周期：启动顺序、进程拓扑与退出

### 9.1 生产环境启动顺序

```mermaid
flowchart TB
    S1["1. 机器人侧控制器上电<br/>监听 ROUTER :8848/:8849, PUB :5555/:5565"] --> S2["2. 相机服务<br/>scripts/start_camera.sh (systemd)"]
    S2 --> S3["3. VLA 推理服务<br/>tests/test_serve2.py (start_model.sh / start_vla.sh)"]
    S3 --> S4["4. 信号控制器<br/>controller/model_signal_ctl.py (tmux)"]
    S4 --> S5["5a. 遥操作 worker<br/>test_real/test_teleop_robot.py"]
    S4 --> S6["5b. 评测 worker<br/>teleop/eval_worker.py (加载 v8/v9)"]
    S5 --> S7["6. Web 控制台<br/>teleop/web_app.py / run_dashboard_only.py"]
    S6 --> S7
```

顺序约束：**推理服务先起，信号控制器后起**（`start_model.sh` 注释明确）；遥操作与回放不能同时 bind 8848。

### 9.2 进程协调机制

- **PID 文件**：`teleop/supervisor.py` 把 worker PID 写入 `test_real/.runtime/teleop_worker.pid`，Web 控制台据此判断"遥操作是否活着"，并扫 `/proc` 兜底清理残留。
- **进度 JSON**：录制任务状态文件供面板轮询（见[链路四](#ch6)）。
- **ZMQ IPC**：eval_worker 在固定 IPC 上接收 pause/stop_and_record/status。

### 9.3 退出与清理

`teleop.py` 注册 SIGINT/SIGTERM → `_shutdown` 事件 → 主循环检测后 break → `finally` 依次：

1. 断开 ROS 相机；
2. `robot.close()`（停发送线程、关 socket，LINGER=0 秒断）；
3. 注销 PID 文件；
4. `bg_recording.shutdown(timeout=900)`：**先 join 队列等全部写完，再发哨兵停线程**——宁可退出慢，不丢数据；
5. `data_saver.finalize()` 写统计量收尾。

> **面试深挖点**
> - 为什么用 PID 文件而不是 socket 心跳做进程存活判断？
> - 优雅退出为什么要"先 join 队列再发哨兵"？顺序反了会怎样？

---

<a id="ch10"></a>
## 10. 快速上手实操

本副本已完成无硬件纯仿真适配，**直接引用 `RUNBOOK.md`，不重复其内容**。以下为验证过的入口与验收标准。

### 10.1 已验证入口

```bash
cd /home/shaw/Projects/robosim-dev

# 环境自检（eaik / mujoco / EGL 渲染）
.venv/bin/python scripts/check_env.py

# 最小仿真闭环：3 并行 MuJoCo 环境 + fake model，各跑 5 步
bash scripts/run_sim_demo.sh

# 渲染一张机器人场景图到 outputs/
.venv/bin/python scripts/render_smoke.py
```

| 步骤 | 验收标准 |
|---|---|
| 环境自检 | 无导入错误，EGL 上下文创建成功 |
| 仿真闭环 | 3 环境各完成 5 步，退出码 0 |
| 渲染冒烟 | `outputs/sim_smoke_ground_cam.png` 可见机器人场景 |

环境要点：依赖在项目内 `.venv`（Python 3.10），torch 为 CPU 版（纯仿真够用）；numpy 被 lerobot 升到 2.2.6（原 requirements 为 1.26.4），跑数据处理脚本遇不兼容再处理。删除环境只需删 `.venv`，零残留。

### 10.2 待补实操（按学习路线）

1. **mock 评测闭环**：起 `test_real/mock_model_server.py` + `ModelMonitor` 客户端，验收"收到 32 步动作序列、约 0.3 s 模拟延迟"。
2. **数据集写读冒烟**：`build_frame_data_from_ros_images(images={})` 合成帧（自动补黑图）→ DataSaver 写盘 → LeRobotDataset 读回核对。**注意用全新目录**（DataSaver 初始化会删同名旧目录）。
3. **C++ 通信层改写**：cppzmq 重写 `ArmStateSubscriber`（SUB + 最新值缓存），对接假状态发布器测延迟——简历"复现并改进"口径的支撑材料。
4. **ROS2 相机链路**：复用 Humble 环境发假压缩图到 `/phi/camera/*`，验证 `RosCameraManager` 订阅。

**总纪律**：不直接跑 `teleop/teleop.py` 主程序（需 VR 硬件，stub 只保证不报错）；跑任何 test 脚本前先扫头部常量，写死路径改相对、真机 IP 改 127.0.0.1。

---

<a id="ch11"></a>
## 11. 避坑与代码坏味道清单

| # | 位置 | 现象 | 风险/建议 |
|---|---|---|---|
| 1 | `robot/robot.py:151` | `SNDTIMEO=20` 注释写"100ms" | 注释与实现不符；**信代码不信注释** |
| 2 | `utils/data_saver.py` features vs `teleop.py` | 元数据 fps=30，实际控制环 10 Hz | 元数据撒谎，训练做时间对齐/chunk 预测易偏；以实际采样率为准 |
| 3 | `utils/recording_utils.py:79-80` | `head_left/right` 喂同一张 `head_color_image` | 重复视频白占空间；若 intended 双目则未接全 |
| 4 | `utils/data_saver.py:802-803` | `__init__` 对已存在目录 `shutil.rmtree` | 路径配错等于删库；冒烟用全新路径 |
| 5 | `utils/data_saver.py:819-829` | `save_episode/finalize` 吞异常只 print | 写盘失败表面正常退出，实际丢 episode；应记入失败任务表 |
| 6 | `teleop/teleop.py:300,356` | 图像计时复用 `start` 变量 | 周期测量漏算前段耗时，实际频率略低于 10 Hz；用独立变量 |
| 7 | `teleop/teleop.py:328` | `while (not A) or (not B)` | 条件永真（需 A、B 同时按下才假），实际靠 break 跳出；等价 while True |
| 8 | `teleop/teleop.py:248,282` | 每圈新建 ThreadPoolExecutor | 线程创建/GC 抖动；应循环外复用 |
| 9 | `tests/test_sim_teleop.py` 等 | 写死 `/home/nvidia/...`、`192.168.x.x` | 换环境必改；跑前扫常量 |
| 10 | `config/constants.py` | 8849 既是副控制端口（机器人主机）又是模型观测端口（localhost） | 不同主机不冲突，但极易误读；文档/注释应标明主机 |
| 11 | `assets/test_data/` | 视频为占位空壳（RUNBOOK 已注明） | **不能用于回放验证**；需真实数据集 |
| 12 | features `base_pitch` vs 订阅器注释 `base_yaw` | 下标 3 命名不一致 | 按底盘朝向角理解，以机器人侧定义为准 |
| 13 | features 声明 `av1` vs create 传 `vcodec="h264"` | 编码声明与实际可能不一致 | 以 LeRobot 实际落盘编码为准，元数据需核对 |
| 14 | `recording_utils._depth_to_rgb_u8` | 深度伪彩色化有损 | 可视化用途；度量深度需另存原始张量 |
| 15 | `robot/robot.py · get_state` | `base_arr[:2]` 取反 | 坐标系约定，非 bug；改动前查两侧定义 |

---

<a id="ch12"></a>
## 12. 历史脚本分类索引

仓库 `tests/` 与 `test_real/` 含大量历史版本与一次性实验。**规则：带 copy 后缀的不跑；跑前查头部常量；评测认准最新版。**

| 类别 | 代表文件 | 状态/用途 |
|---|---|---|
| 评测方案演进 | `test_real/test_eval_robot_v2…v9.py`、`eval_v1/v2.py` | v9 最新；eval_v1 被信号控制器引用；其余为历史迭代 |
| 遥操作实验 | `test_real/test_teleop_robot*.py`、`teleop_web.py`、`tests/test_teleop*.py` | 真机遥操作各阶段实验；主入口见 `teleop/teleop.py` |
| 数据回放 | `test_real/replay.py`、`test_replay_robot*.py`、`tests/test_replay.py` | 数据集 control 列回放；需真实数据集 |
| Mock/联调 | `mock_model_server.py`、`mock_model_server_pi.py`、`mock_vla_signal_pub.py` | 无硬件联调标配 |
| 相机调试 | `tests/test_realsense*.py`、`test_zed*.py`、`test_orbbec*.py`、`test_ros_image*.py` | 各相机驱动与 ROS 图像同步实验 |
| 通信调试 | `tests/zmq/`、`test_base_zmq.py`、`test_websocket_server.py`、`debug_zmq_pic*.py` | ZMQ/WebSocket 模式验证 |
| 数据集工具 | `tests/dataset/`、`utils/data_prepare/`、`tests/read_parquet.py`、`resample_data.py` | 数据清洗、合并、delta 计算、编码转换 |
| 数学/几何验证 | `tests/test_ik.py`、`test_rot.py`、`com_transform.py`、`action_change.py` | 旋转/变换/动作协议验证 |
| 仿真 | `tests/test_sim_teleop.py`、`test_teleop_sim_robot.py`、`envs/` | 仿真遥操作与并行仿真 |
| 副本/废弃 | `*copy*.py`、`test_serve_old.py`、`control2control_ikfkcopy.py` | 备份或旧版，不建议运行 |

---

<a id="glossary"></a>
## 附录 A：术语表

> 每条格式：**定义** → **在本项目中所指** → **代码锚点**。

<a id="g01"></a>
**G01 · 遥操作（Teleoperation）**
- 定义：操作员通过主端设备（手柄/VR/主机械臂）实时控制从端机器人，主从之间存在映射关系。
- 本项目：PICO VR 全身追踪 → 双臂/人形机器人跟随，用于示教数据采集。
- 锚点：`teleop/teleop.py · main`。

<a id="g02"></a>
**G02 · 模仿学习（Imitation Learning）**
- 定义：从专家示教数据中学习策略的监督式学习范式，区别于强化学习的试错优化。
- 本项目：遥操作采集的 (观测, 动作) 对用于训练 VLA 策略。
- 锚点：`utils/data_saver.py`、`utils/action_delta.py`。

<a id="g03"></a>
**G03 · VLA 模型（Vision-Language-Action）**
- 定义：以视觉与语言为输入、直接输出机器人动作的多模态策略模型。
- 本项目：训练在外部仓库；本仓库提供推理服务客户端与评测闭环。
- 锚点：`model/model_cli.py`、`tests/test_serve2.py`。

<a id="g04"></a>
**G04 · 回合（Episode）**
- 定义：一次完整任务尝试的帧序列，是机器人数据集的最小归档单位。
- 本项目：从按 A 开始到按 Y 结束的一段遥操作记录。
- 锚点：`utils/recording_utils.py · save_episode_frames`。

<a id="g05"></a>
**G05 · 逆运动学（Inverse Kinematics, IK）**
- 定义：给定末端执行器目标位姿，求解满足该位姿的关节角。
- 本项目：mink 微分 IK，把 VR 手部目标翻译成 6 关节角。
- 锚点：`IK/mink_IK.py · inverse_kinematics_from_xyz_wxyz`。

<a id="g06"></a>
**G06 · 正运动学（Forward Kinematics, FK）**
- 定义：给定关节角，计算末端执行器位姿。
- 本项目：IK 解回代验算可达位姿；状态拼装时的位姿来源之一。
- 锚点：`IK/mink_IK.py · forward_kinematics_xyz_quat`。

<a id="g07"></a>
**G07 · 末端执行器（End-Effector）**
- 定义：运动链末端直接执行任务的部件（夹爪/灵巧手/工具）。
- 本项目：左右臂 link6 + 夹爪，位姿即协议中 8–14 / 16–22 维。
- 锚点：`IK_PARAMS · ee_link`。

<a id="g08"></a>
**G08 · 位姿（Pose）**
- 定义：位置（3 维）+ 姿态（旋转）的合称，共 6 自由度。
- 本项目：xyz + 四元数 wxyz 共 7 个数表示。
- 锚点：`utils/action_delta.py`。

<a id="g09"></a>
**G09 · 四元数（Quaternion）**
- 定义：用 4 个数 (w,x,y,z) 表示三维旋转，无万向节锁，插值方便；q 与 −q 等价。
- 本项目：通信与几何计算统一 wxyz 序；注意与 scipy 的 xyzw 序转换。
- 锚点：`utils/action_delta.py · quat_delta_log`。

<a id="g10"></a>
**G10 · 6D 旋转表示（6D Rotation Representation）**
- 定义：取旋转矩阵前两列共 6 个数表示旋转，连续且无歧义，适合神经网络回归（Zhou et al., 2019）。
- 本项目：喂模型前 `origin2rot6d` 把 24 维转 28 维。
- 锚点：`utils/action_delta.py · origin2rot6d / rot6d2origin`。

<a id="g11"></a>
**G11 · 增量动作（Delta Action）**
- 定义：以相对变化量（而非绝对目标）表示的动作；位置用差、旋转用相对旋转。
- 本项目：action = control 与 state 之差，是模型学习标签。
- 锚点：`utils/action_delta.py · compute_action / compute_action_6d`。

<a id="g12"></a>
**G12 · 关节空间 / 笛卡尔空间（Joint / Cartesian Space）**
- 定义：前者以关节角为坐标，后者以末端位姿为坐标；两者经 FK/IK 互转。
- 本项目：`is_joint` 开关切换 22 维关节角协议或 24 维笛卡尔协议。
- 锚点：`robot/robot.py · Robot.get_state`。

<a id="g13"></a>
**G13 · 速率控制（Rate Control）**
- 定义：输入偏转映射为输出变化速率，输出经时间积分得到；对比位置控制（输入直接映射输出）。
- 本项目：扳机/握持键 → 夹爪开度变化速率 → 积分得开度指令。代码标识符 `_gripper_integral` 仅指积分实现。
- 锚点：`utils/teleop_utils.py · get_action`。

<a id="g14"></a>
**G14 · 离合（Clutching）**
- 定义：遥操作中断开/重设主从映射基准的机制，允许操作员调整自身姿势而不带动从端。
- 本项目：relative 模式按 A 时记录主从基准，之后只跟随增量。
- 锚点：`teleop/teleop.py · main`（relative_base_control/state）。

<a id="g15"></a>
**G15 · 可达性校验（Reachability Check / FK 回代）**
- 定义：验证目标位姿是否在工作空间内；不可达时以最近可达位姿替代。
- 本项目：IK 解经 FK 回代，用可达位姿替换原始目标后落盘。
- 锚点：`utils/teleop_utils.py · get_action`。

<a id="g16"></a>
**G16 · 微分逆运动学（Differential IK）与二次规划（QP）**
- 定义：以末端误差为任务代价，解 QP 得关节速度增量并积分逼近目标的数值 IK 方法。
- 本项目：mink.solve_ik + configuration.integrate_inplace 迭代收敛。
- 锚点：`IK/mink_IK.py · _converge_ik`。

<a id="g17"></a>
**G17 · 阻尼（Damping, Levenberg–Marquardt）**
- 定义：在最小二乘/QP 中加入正则项，抑制奇异位形附近解的速度爆炸。
- 本项目：`lm_damping=0.5`（任务层）与 `damping=1e-3`（求解层）。
- 锚点：`teleop/teleop.py · IK_PARAMS`、`IK/mink_IK.py · _converge_ik`。

<a id="g18"></a>
**G18 · ZMQ（ZeroMQ）**
- 定义：无 broker 的异步消息库，提供 PUB/SUB、REQ/REP、PUSH/PULL、DEALER/ROUTER 等套接字模式。
- 本项目：控制下发、状态订阅、模型观测/动作交换的传输层。
- 锚点：`robot/robot.py`、`model/model_cli.py`。

<a id="g19"></a>
**G19 · PUB/SUB（发布/订阅）**
- 定义：一对多广播模式，订阅者按主题过滤，不保证送达。
- 本项目：机器人状态广播、模型动作广播。
- 锚点：`robot/state_subscriber.py`。

<a id="g20"></a>
**G20 · REQ/REP（请求/回复）**
- 定义：严格一问一答的同步模式。
- 本项目：仅用于启动确认 `send_start_confirmation`。
- 锚点：`robot/robot.py`。

<a id="g21"></a>
**G21 · DEALER/ROUTER**
- 定义：异步双向、可多对一的模式；ROUTER 按身份牌（IDENTITY）区分对端。
- 本项目：控制命令可靠有序下发，机器人端按身份仲裁指令来源。
- 锚点：`robot/robot.py · Robot.__init__`。

<a id="g22"></a>
**G22 · CONFLATE（消息合并 / 最新值语义）**
- 定义：ZMQ 订阅选项，只保留最后一条消息，旧消息被覆盖。
- 本项目：状态与动作订阅均开启，保证读到最新值。
- 锚点：`robot/state_subscriber.py · _make_sub_socket`、`model/model_cli.py`。

<a id="g23"></a>
**G23 · 高水位（HWM, High Water Mark）**
- 定义：ZMQ 内部收发缓冲的消息数上限，超限按模式阻塞或丢弃。
- 本项目：`SNDHWM=10` 限制发送缓冲。
- 锚点：`robot/robot.py:150`。

<a id="g24"></a>
**G24 · drop-oldest（丢旧策略）**
- 定义：队列满时丢弃最旧元素、保留最新元素的丢弃策略。
- 本项目：控制队列满时丢最旧指令，防止重放过期动作。
- 锚点：`robot/robot.py · ControlSenderThread.put_control`。

<a id="g25"></a>
**G25 · 有界队列（Bounded Queue）**
- 定义：容量受限的队列，是背压与丢弃策略的载体。
- 本项目：控制队列 maxsize=10、观测队列 maxsize=100。
- 锚点：`robot/robot.py`、`model/model_cli.py`。

<a id="g26"></a>
**G26 · 守护线程（Daemon Thread）**
- 定义：主线程退出时不阻止进程结束的后台线程。
- 本项目：发送/接收线程均为 daemon，配合显式 stop/join 做优雅退出。
- 锚点：`robot/robot.py · ControlSenderThread`。

<a id="g27"></a>
**G27 · 浅拷贝（Shallow Copy）**
- 定义：只复制容器结构，内部对象共享引用。
- 本项目：`list(frames)` 提交落盘队列，避免深拷贝大图卡控制环。
- 锚点：`teleop/recording_pool.py · submit_save`。

<a id="g28"></a>
**G28 · ROS2 话题（Topic）**
- 定义：ROS2 中基于 DDS 的发布/订阅通信通道，消息按类型定义。
- 本项目：相机压缩图像、底盘/腰部状态、VLA 启停控制均走话题。
- 锚点：`camera/ros_camera.py`、`controller/model_signal_ctl.py`。

<a id="g29"></a>
**G29 · 压缩图像话题（compressed / compressedDepth）**
- 定义：`sensor_msgs/CompressedImage`，彩色为 JPEG、深度为压缩 16-bit 单通道。
- 本项目：`/phi/camera/*/color/image_raw/compressed` 等 6 路。
- 锚点：`teleop/ros_camera_manager.py · RosCameraManagerConfig`。

<a id="g30"></a>
**G30 · LeRobot 数据集**
- 定义：Hugging Face 的机器人数据集格式与库：视频存图像、parquet 存张量、meta 存特征与统计。
- 本项目：落盘与训练加载的标准格式。
- 锚点：`utils/data_saver.py · DataSaver`。

<a id="g31"></a>
**G31 · Parquet（列式存储）**
- 定义：按列组织的压缩存储格式，支持按列直读与高效压缩。
- 本项目：每帧 state/action/control/标签存 parquet。
- 锚点：LeRobot `data/chunk-*/file-*.parquet`。

<a id="g32"></a>
**G32 · 视频编码（H.264 / AV1）**
- 定义：利用帧间冗余压缩图像序列的编码标准。
- 本项目：图像帧编码为 mp4；注意 features 声明 av1 与 create 传 h264 的不一致（避坑 #13）。
- 锚点：`utils/data_saver.py`。

<a id="g33"></a>
**G33 · 元数据（Metadata / stats）**
- 定义：描述数据的数据：特征表、帧数、fps、路径模板、字段统计量。
- 本项目：`meta/info.json` 与 `meta/stats.json`，finalize 时生成。
- 锚点：`assets/test_data/meta/info.json`（样例）。

<a id="g34"></a>
**G34 · MuJoCo**
- 定义：高性能刚体物理引擎，广泛用于机器人仿真与强化学习。
- 本项目：虚拟机器人环境、虚拟相机渲染、mink IK 的底层模型。
- 锚点：`envs/env.py · SimEnv`。

<a id="g35"></a>
**G35 · URDF / MJCF**
- 定义：URDF 为 ROS 机器人描述格式；MJCF 为 MuJoCo 原生模型格式（XML）。
- 本项目：`assets/` 下各版本机器人模型；mink 需 MJCF + URDF 双路径。
- 锚点：`assets/arm_0128_mink/`、`assets/wheel_robot_*/`。

<a id="g36"></a>
**G36 · sim-to-real（仿真到真机迁移）**
- 定义：把仿真中验证/训练的策略迁移到真机，需处理建模误差、噪声、时延等 gap。
- 本项目：仿真链路用于控制逻辑与数据管线验证，真机链路共用同一协议。
- 锚点：`envs/` vs `robot/`。

<a id="g37"></a>
**G37 · 里程计（Odometry）**
- 定义：由轮速/IMU 等推算的载体位姿估计，存在累积漂移。
- 本项目：底盘 x/y/z/朝向来源，经 ROS2 订阅。
- 锚点：`robot/robot_base_subscriber.py`。

<a id="g38"></a>
**G38 · 控制频率 / 控制周期（Control Rate / Period）**
- 定义：控制环每秒迭代次数及其倒数；决定指令更新节奏。
- 本项目：决策环 10 Hz（0.1 s），下发环上限 200 Hz（5 ms）。
- 锚点：`teleop/teleop.py · CONTROL_FREQ`、`robot/robot.py · send_interval`。

<a id="g39"></a>
**G39 · 进程间通信（IPC）**
- 定义：同机进程间通信；ZMQ 提供 `ipc://` 传输（Unix domain socket，仅 Linux）。
- 本项目：仿真/回放 bind `ipc:///tmp/teleop_8848`；eval_worker 控制通道。
- 锚点：`teleop/replay_worker.py`、`teleop/eval_worker.py`。

<a id="g40"></a>
**G40 · Pickle 序列化**
- 定义：Python 对象二进制序列化协议，可携带 numpy 数组。
- 本项目：观测消息用 pickle（动作回传用 JSON）；注意跨语言/安全边界。
- 锚点：`model/model_cli.py · _obs_send_loop`。

<a id="g41"></a>
**G41 · PID 文件**
- 定义：把进程号写入约定文件，供其他进程判断存活与清理残留。
- 本项目：Web 控制台据此判断遥操作 worker 状态。
- 锚点：`teleop/supervisor.py`。

<a id="g42"></a>
**G42 · tmux / systemd**
- 定义：tmux 为终端复用器（后台会话管理）；systemd 为 Linux 服务管理器。
- 本项目：信号控制器用 tmux 启停；相机服务用 systemd 开机自启。
- 锚点：`start_signal_ctl.sh`、`scripts/start_camera.md`。

<a id="g43"></a>
**G43 · EGL 离屏渲染**
- 定义：不经窗口系统、直接走 GPU 的 OpenGL 渲染路径，适合无头环境。
- 本项目：`MUJOCO_GL=egl`，WSL2 GPU 直通已验证出图。
- 锚点：`scripts/run_sim_demo.sh`。

<a id="g44"></a>
**G44 · 替身（Stub）**
- 定义：以最小实现替代真实依赖的测试替身，保证接口可调、行为可控。
- 本项目：`stubs/xrobotoolkit_sdk.py` 替代 VR SDK，仅本 venv 生效。
- 锚点：`stubs/`、`RUNBOOK.md`。

<a id="g45"></a>
**G45 · 动作序列（Action Chunk）**
- 定义：策略一次预测的未来若干步动作序列，逐步执行以摊薄推理延迟。
- 本项目：mock 服务一次返回 32 步；评测端展开为 targets 逐步下发。
- 锚点：`test_real/mock_model_server.py · LEN_SEQUENCE`、`test_real/eval_v1.py`。

<a id="g46"></a>
**G46 · 关节限幅（Joint Clipping / Limits）**
- 定义：把关节指令约束在物理/安全范围内的饱和处理。
- 本项目：头部电机 ±45° 限幅；IK 解的关节限位校验。
- 锚点：`teleop/teleop.py · main`、`IK/mink_IK.py · _check_joint_limits`。

<a id="g47"></a>
**G47 · 伪彩色（Pseudocolor）**
- 定义：把单通道标量场映射为彩色图像以便可视化，度量信息有损。
- 本项目：深度图 min-max 归一化 + JET 色图转 RGB 后编码。
- 锚点：`utils/recording_utils.py · _depth_to_rgb_u8`。

<a id="g48"></a>
**G48 · 等比补边（Letterbox / Pad-and-Resize）**
- 定义：先补边成正方形再缩放，保持宽高比不变形。
- 本项目：相机图像统一补黑边到 256×256。
- 锚点：`utils/image_util.py · resize_pad_square`。

---

<a id="ports"></a>
## 附录 B：端口与话题速查

| 用途 | 传输 | 地址 | 方向（本仓库视角） |
|---|---|---|---|
| 控制下发（主） | ZMQ DEALER | `tcp://192.168.2.100:8848` | connect |
| 控制下发（副） | ZMQ DEALER | `tcp://192.168.2.100:8849` | connect |
| 右臂状态 | ZMQ SUB | `tcp://192.168.2.100:5555` | connect |
| 左臂状态 | ZMQ SUB | `tcp://192.168.2.100:5565` | connect |
| 状态（IPC 变体） | ZMQ SUB | `ipc:///tmp/dm_motor_{port}.sock` | connect |
| 仿真/回放控制 | ZMQ PUB | `tcp://*:8848` + `ipc:///tmp/teleop_8848` | bind |
| 模型观测 | ZMQ PUSH | `tcp://127.0.0.1:8849` | connect |
| 模型动作 | ZMQ SUB | `tcp://127.0.0.1:8850` | connect |
| 相机彩色 | ROS2 话题 | `/phi/camera/{head,left_arm,right_arm}/color/image_raw/compressed` | subscribe |
| 相机深度 | ROS2 话题 | `/phi/camera/.../depth/.../compressedDepth` | subscribe |
| VLA 启停 | ROS2 话题 | `/phi/algo/vla/control` | subscribe |
| VLA 反馈 | ROS2 话题 | `/phi/algo/vla/feedback` | publish |

> 注意 8849 的双重身份：机器人主机的副控制端口 vs 本机的模型观测端口，主机不同故不冲突，读代码时务必看清主机前缀。

---

*文档结束。术语以领域标准表述为准；代码标识符与本文术语不一致处，以术语表解释为准、标识符仅作锚点。*
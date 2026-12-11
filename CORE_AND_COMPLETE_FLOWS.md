# robosim 核心流程与完整流程

> 本文根据当前工作区源码整理，主要代码入口见每节的代码锚点。它描述仓库中可追踪的实现，不代表所有硬件链路都已在本环境运行验证。机器人控制器、ROS 2 相机、XR 设备和模型服务均属于外部依赖。
>
> 图中的连线由 Mermaid 根据节点关系自动排布，箭头表示数据或控制方向。若阅读器不支持 Mermaid，可按图下方的编号步骤阅读。

## 1. 阅读路线与范围

本文把“完整流程”按一次机器人任务的生命周期展开：准备运行环境与外部服务，启动控制程序，获取观测或操作者输入，计算目标，发送控制，采集与保存数据，执行回放或模型评测，最后停止进程并释放资源。

仓库同时包含可复用模块、直接运行脚本、测试脚本和多代实验实现。本文将 `teleop/teleop.py` 作为模块化遥操作主循环的说明入口，将 Web 控制台当前配置的 `test_real/test_teleop_robot.py` 和 `teleop/eval_worker.py` 分开介绍。`test_real/` 中的 `eval_v1.py`、`test_eval_robot_v2.py` 至 `test_eval_robot_v9.py` 是不同实验版本，不能视作同一实现的单一调用链。

### 1.1 一页看懂项目

```mermaid
flowchart LR
    XR[XR 手柄与操作者] --> TELEOP[遥操作控制循环]
    CAM[ROS 2 相机] --> OBS[观测与帧数据]
    ROBOT[机器人状态订阅] --> OBS
    TELEOP --> IK[逆运动学与目标位姿]
    IK --> SEND[机器人控制发送]
    SEND --> HW[机器人控制器]
    HW --> ROBOT
    OBS --> SAVE[LeRobot 数据集]
    OBS --> MODEL[模型推理服务]
    MODEL --> EVAL[模型评测循环]
    EVAL --> SEND
    DATA[已有 LeRobot 数据集] --> REPLAY[数据集回放]
    REPLAY --> SEND
    SIM[MuJoCo 仿真环境] --> SIMLOOP[仿真 step 与观测]
    SIMLOOP --> SIM
```

图中主要闭环有三条：遥操作闭环由 XR 输入驱动；模型评测闭环由观测和模型动作驱动；仿真闭环在 MuJoCo 内执行状态更新。数据集回放从已保存的 `control` 序列读取控制目标，是否发送到真机取决于所选回放入口。

### 1.2 模块职责

| 模块 | 职责 | 主要代码 |
|---|---|---|
| `teleop/` | 遥操作主循环、相机管理、Web worker 协调、回放和评测 worker | `teleop.py`、`ros_camera_manager.py`、`eval_worker.py`、`replay_worker.py` |
| `robot/` | 状态订阅、状态向量拼装、ZMQ 控制发送 | `robot.py`、`state_subscriber.py`、`robot_base_subscriber.py` |
| `IK/` | 机器人运动学模型与 IK/FK 求解 | `mink_IK.py`、`base_kinematics.py` |
| `camera/` | ROS 2、ZMQ 相机接口 | `ros_camera.py`、`zmq_camera.py` |
| `model/` | 观测发送和模型动作接收客户端 | `model_cli.py`、`model_cli_v2.py` |
| `envs/` | MuJoCo 单环境和并行环境管理 | `env.py`、`eval.py` |
| `utils/` | 坐标变换、动作表示、数据帧构建与数据集写入 | `teleop_utils.py`、`action_delta.py`、`recording_utils.py`、`data_saver.py` |
| `test_real/` | 真机实验入口、评测版本、回放、mock 服务及调试脚本 | `test_teleop_robot.py`、`eval_v1.py`、`test_eval_robot_v*.py`、`replay.py` |
| `tests/` | 单元测试、硬件接口验证和开发期试验 | 按具体文件查看 |
| `assets/` | URDF、MJCF、网格、机器人配置和样例数据 | 各机器人子目录 |

## 2. 启动前的依赖与运行边界

### 2.1 外部依赖

| 依赖 | 被哪些流程使用 | 源码接口或配置 |
|---|---|---|
| XR/PICO SDK | 遥操作、评测中的人工介入 | `xrobotoolkit_sdk`，由 `controller/xr_pico.py` 等提供接口 |
| 机器人控制器 | 真机启动、回零、控制下发 | `config/constants.py` 中的地址；`Robot` 使用 ZMQ DEALER |
| 机器人状态发布端 | 真机状态反馈 | `robot/state_subscriber.py`，默认 TCP 状态传输 |
| ROS 2 相机与底盘话题 | 图像采集、底盘/躯干状态 | `teleop/ros_camera_manager.py`、`robot/robot_base_subscriber.py` |
| 模型推理服务 | 模型评测 | `model/model_cli.py` 或评测脚本中的客户端；模型本体不在仓库内 |
| LeRobot 数据集 | 采集输出、数据回放、仿真数据读取 | `utils/data_saver.py`、`teleop/replay_worker.py`、`envs/env.py` |
| MuJoCo 模型资产 | 仿真与 mink IK | `assets/` 下的 MJCF/XML 与 URDF |

运行前至少核对 Python 依赖、机器人型号、控制地址、状态传输方式、ROS 2 话题、相机是否发布数据、模型地址与端口、数据集路径和对应机器人模型。`RUNBOOK.md` 记录的是特定 WSL 副本的纯仿真环境，不能直接推断为真机部署步骤。

### 2.2 程序入口按用途区分

| 用途 | 入口 | 行为 |
|---|---|---|
| 模块化遥操作主循环 | `teleop/teleop.py` | 初始化 XR、IK、Robot、ROS 相机，执行控制循环，支持数据采集 |
| Web 控制台 | `test_real/teleop_web.py` | 提供遥操作 worker、评测 worker、数据集回放和数据集浏览 API |
| Web 控制台启动的遥操作 worker | `test_real/test_teleop_robot.py` | 控制台当前启动的脚本，包含自己的遥操作循环实现 |
| Web 控制台启动的评测 worker | `teleop/eval_worker.py` | 以 v8/v9 版本参数导入对应 tester，并提供暂停/停止预测/开始录制控制 |
| 独立真机评测 | `test_real/eval_v1.py` | `RealEnvTester` 模型评测实现，含真机状态、相机、模型通信和控制 |
| 命令行数据集回放 | `test_real/replay.py` | 读取指定数据集 `control`，按周期发送到 Robot，也可同步录制回放过程 |
| 仿真单环境 | `envs/env.py` | MuJoCo 控制器、IK、抓取绑定、图像观测和可选数据记录 |
| 并行仿真示例 | `envs/eval.py` | 启动多个 MuJoCo worker，通过队列分发 action 并回收观测 |

## 3. 核心数据与控制语义

### 3.1 `state`、`control`、`action`

在笛卡尔末端控制和数据集协议中，常见向量为 24 维。`utils/action_delta.py` 中也有 28 维的 6D 旋转表示。具体使用哪一种取决于调用入口和数据格式，读写数据时应同时确认字段形状与旋转表示。`teleop/teleop.py` 在遥操作录制路径中会将部分 24 维笛卡尔向量变换为 28 维特征。

| 名称 | 含义 | 常见来源/用途 |
|---|---|---|
| `state` | 机器人当前测得或仿真当前状态 | 状态订阅器、MuJoCo 状态 |
| `control` | 本周期希望机器人到达的控制目标 | VR 映射、回放数据、模型动作解码 |
| `action` | 用于描述状态或控制变化的动作标签 | 数据集训练标签或模型输出；其增量/绝对语义取决于具体入口 |

24 维笛卡尔向量在 `robot/robot.py · Robot.get_state` 中按底盘/躯干、头部、右末端、右夹爪、左末端、左夹爪等槽位拼接。该向量存在布局与机型差异，必须以实际生产者和消费者为准。举例而言，`get_state()` 的笛卡尔分支将右臂卡笛尔状态写入 `[8:15]`，左臂写入 `[16:23]`，夹爪状态位于 15 和 23；底盘与腰部数据只在相应订阅数据可用时写入。

在 `utils/action_delta.py · compute_action` 中，位置等线性量按差值计算，旋转按相对旋转计算，夹爪槽位保留为绝对值。因此不能将所有字段一概称为逐维相减的“增量”。使用 `compute_action_6d` 时，应按该函数定义和数据集特征解释 28 维协议。另需留意，`Robot.get_state()` 的无状态消息分支会返回全零向量，其中姿态槽位也为零四元数；该占位值不能作为有效旋转直接参与几何运算。

### 3.2 姿态与运动学术语

| 术语 | 含义及本项目中的作用 |
|---|---|
| 坐标系（coordinate frame） | 描述位置和姿态所依附的参考系。VR、腰部、机器人基座和末端坐标系之间需要按约定变换。 |
| 位姿（pose） | 刚体的位置与姿态组合。本项目常以 xyz 加四元数表示末端位姿。 |
| 四元数（quaternion） | 四维旋转表示。SciPy 接口使用 xyzw 时，项目协议中有些代码使用 wxyz，调用边界需要显式换序。 |
| 6D 旋转表示（6D rotation representation） | 由旋转矩阵前两列构造的连续旋转参数化，本项目用于部分模型/数据集特征；转换代码在 `utils/action_delta.py`。 |
| 逆运动学（inverse kinematics, IK） | 根据末端目标位姿求关节变量。 |
| 正运动学（forward kinematics, FK） | 根据关节变量计算末端位姿。 |
| 微分逆运动学（differential IK） | 通过局部速度关系迭代求关节变化量。`IK/mink_IK.py` 使用 mink 相关求解逻辑。 |
| 可达性 | 目标位姿是否能由给定机械臂关节范围和构型实现。源码中部分路径通过 IK 求解后再 FK 得到实际可达位姿。 |
| 速率控制（rate control） | 输入决定输出变化速率。VR 扳机相关逻辑用速率随时间更新夹爪开度，代码变量名中的 `integral` 是实现细节，不是领域术语。 |
| 离合（clutching） | 暂停主从映射并重设输入基准，使操作者可重新定位手柄而不让机器人跟随该绝对位移。相对模式在遥操作代码中锚定 VR 控制与机器人状态。 |
| 动作序列（action chunk） | 模型一次输出的多步动作序列。评测实现可将序列转换为逐步控制目标。 |

## 4. 遥操作完整流程

### 4.1 初始化与进入待机

`teleop/teleop.py · main` 的主要准备顺序如下：

1. 安装 SIGINT/SIGTERM 处理器，清除退出标志。
2. 初始化 XR SDK。
3. 初始化 `MinkIKKinematics`，载入对应 URDF/MJCF 模型。
4. 从环境变量和 `config/constants.py` 读取机器人类型、控制端点、状态传输方式和控制模式。
5. 创建 `Robot`，启动控制发送线程与状态订阅。
6. 创建 ROS 相机管理器并订阅头部、左右手臂彩色/深度图像。
7. 按 `save_data` 决定是否初始化 LeRobot 数据写入器和后台保存线程。
8. 通过 `Robot` 发送 `start` 和 `back_zero`，等待机器人初始化。
9. 登记 worker PID，进入等待 XR 按键的状态。

当前 Web 控制台的遥操作启动端点会通过子进程启动 `test_real/test_teleop_robot.py`，不是 `teleop/teleop.py`。两者流程相似，但应以各自文件的实现作为事实依据。

### 4.2 每个控制周期

```mermaid
flowchart TD
    A[读取 XR 手部与身体姿态] --> B[转换到机器人控制坐标系]
    B --> C[计算末端目标与夹爪命令]
    C --> D[逆运动学求关节解]
    D --> E[正运动学计算可达末端位姿]
    E --> F{控制模式}
    F -->|absolute| G[直接采用绝对目标]
    F -->|relative| H[相对基准计算位姿变化并映射到机器人状态]
    G --> I[按机型处理头部/腰部目标]
    H --> I
    I --> J[发送 body_ctl 控制消息]
    J --> K[Robot 控制队列与 ZMQ 发送线程]
    K --> L[机器人控制器]
    L --> M[状态发布端]
    M --> N[Robot.get_state 获取状态]
    N --> O{是否处于录制状态}
    O -->|是| P[获取 ROS 图像并构建数据帧]
    O -->|否| Q[仅维持控制与状态更新]
    P --> R[缓存当前 episode 帧]
    Q --> S[等待控制周期]
    R --> S
    S --> A
```

控制周期在 `teleop/teleop.py` 中配置为 10 Hz。`robot/robot.py · ControlSenderThread` 默认发送间隔为 5 ms，即发送线程目标间隔约 200 Hz。前者计算/更新目标，后者按队列发送消息；实际频率仍受求解、通信和系统调度影响。

### 4.3 XR 按键与 episode 状态

遥操作按键逻辑在不同入口可能有差别。`teleop/teleop.py` 的主循环注释和实现体现如下状态转换：

| 状态/输入 | 行为 |
|---|---|
| 首次待机按 A | 采样当前 VR 目标并发送 `together`，随后进入遥操作状态 |
| 遥操作中再次按 A | 开始缓存一条录制 episode |
| 录制中按 Y | 结束当前录制，等待保存/丢弃选择 |
| Y 后按 A | 把帧交给后台保存队列；无后台队列时直接保存 |
| Y 后按 B | 丢弃本条缓存帧 |
| 待机按 X | 结束主循环并进入清理 |

源码内按键轮询有去抖/松手等待和不同脚本版本差异，操作前应对照目标入口。Web 控制台页面本身显示状态和日志，按键动作仍由 XR 输入或 worker API 控制。

### 4.4 坐标映射、IK 与夹爪控制

1. `utils/teleop_utils.py` 将 XR 手部位姿变换到腰部相对坐标，再通过轴变换映射到机器人坐标系。
2. `get_action()` 将手柄输入变成机器人末端目标，调用 IK 求关节解。
3. 某些代码路径用 FK 将求得的关节解转换回末端位姿，使后续控制和记录使用模型可实现的位姿。
4. 夹爪输入按具体入口的函数映射为开度或开度变化速率。相关速率型实现应称为“夹爪开度速率控制”，代码变量名 `gripper_integral` 只是内部实现标识符。
5. `TELEOP_CONTROL_MODE=relative` 时，用初始 VR 控制和机器人状态建立相对映射基准；absolute 模式直接使用变换后的目标。
6. 部分机型分支会固定头部或腰部槽位，不能将特定索引的含义推广到所有机器人型号。

### 4.5 遥操作录制与保存

录制帧由 `utils/recording_utils.py · build_frame_data_from_ros_images` 构造，包含图像、状态、动作、控制目标、任务标识和成功/遥操作标记。深度图在该代码路径中会被转成伪彩色 RGB 图，再与彩色图一起写入视频特征；这是一种可视化编码，并非保留原始深度数值的无损存储。

```mermaid
flowchart TD
    A[录制中每个控制周期] --> B[读取最新 ROS 图像]
    A --> C[读取 state 与 control]
    B --> D[尺寸调整与色彩/深度图转换]
    C --> E[转换到数据集旋转表示并计算 action]
    D --> F[构建单帧字典]
    E --> F
    F --> G[episode 帧缓存]
    G --> H{结束时选择}
    H -->|保存| I[加入后台线程保存队列]
    H -->|丢弃| J[清空内存帧缓存]
    I --> K[DataSaver.add_frame]
    K --> L[DataSaver.save_episode]
    L --> M[LeRobot episode 文件与视频]
    M --> N[退出时 finalize 数据集]
```

线程版异步保存让控制循环不必同步等待视频编码和文件写入。`BackgroundRecordingSaver` 用单 worker 顺序访问 `DataSaver`，退出时会等待队列完成。该模块还提供独立进程保存函数 `submit_save_process`，但当前 `teleop/teleop.py` 使用的是线程版。episode 成功标志由调用端选择是否标记最后一帧；该标志表达任务标注，不是由统一成功判定器自动推断。

## 5. 实时通信与机器人状态反馈

### 5.1 控制下发路径

1. `Robot.send_body_control()` 构造 `body_ctl` 消息，控制向量转成普通列表并附时间戳。
2. 消息进入 `ControlSenderThread` 的有界队列。
3. 队列满时，源码采用丢弃较旧控制消息、保留较新控制消息的策略。
4. 发送线程按设定间隔从队列取消息，通过 ZMQ DEALER 发送到配置的控制端点。
5. `Robot.close()` 停止控制线程并关闭 socket。

### 5.2 状态获取路径

1. `ArmStateSubscriber` 分别订阅双臂状态端口，接收循环维护最新值。
2. 人形机型可额外通过 ROS 2 订阅底盘里程计/躯干状态。
3. `Robot.get_state()` 将双臂笛卡尔状态、夹爪状态以及可用的底盘状态按当前布局拼成数组。
4. 如果尚无双臂消息，当前实现返回零向量；调用端应结合日志/连接状态判断这是否代表有效观测。

ZMQ DEALER/ROUTER、PUB/SUB、REQ/REP 是不同 socket pattern，不能仅按“可靠/不可靠”概括。状态订阅中的 `CONFLATE` 表示保留最新消息语义，适合消费最新状态，但不适合要求逐条处理全部历史样本的任务。

## 6. 数据集与数据后处理

### 6.1 数据集落盘

`utils/recording_utils.py` 初始化 `DataSaver`，特征定义位于 `utils/data_saver.py`。写入过程包含 `add_frame`、`save_episode`，进程生命周期结束时调用 `finalize`。LeRobot 数据集目录可包含按列存储的 Parquet 数据、视频文件和 `meta` 下的数据集信息/统计信息。

图像和状态是否有效取决于输入源。相机帧缺失时 `build_frame_data_from_ros_images` 会用零图像填充，因而“数据集有图像字段”不等于相机当时成功提供了图像。质量检查应查看帧时间、图像内容、状态数值、控制目标和 episode 标签。

### 6.2 数据后处理入口

`utils/data_prepare/` 是离线数据处理脚本集合，主要类别如下：

| 任务 | 脚本示例 |
|---|---|
| 合并数据集/episode | `merge.py`、`merge_ds.py`、`merge_eval_data.py`、`merge_eval_data_succ.py` |
| 修改任务标签、删除 episode 或空操作 | `modify_task.py`、`delete_ep.py`、`noops.py` |
| 动作坐标/表示转换 | `action_delta.py`、`calc_delta_action.py`、`cart2joint.py`、`rot26d.py`、`control-state.py` |
| 图像标注与关键点 | `bbox.py`、`keypoint.py`、`draw.py` |
| 数据读取与检查 | `load_ds.py` |

这些脚本是独立工具，不构成自动串接的统一训练数据管线。每个脚本的输入路径、输出路径、字段假设和覆盖行为需要按文件单独确认。

## 7. 数据集回放完整流程

仓库存在两种回放方式，执行目标不同。

| 回放入口 | 数据来源与输出 |
|---|---|
| `teleop/replay_worker.py` | Web 控制台调用；读取 LeRobot 的 `control` 字段，将 24 维或 28 维控制向量解码后，通过本机 PUB 地址广播 |
| `test_real/replay.py` | 命令行真机回放；加载指定 episode 的 `control` 序列，调用 `Robot.send_body_control()` 发送到机器人；可同步录制回放观测 |

### 7.1 Web 回放 worker

```mermaid
flowchart TD
    A[Web API 收到数据集路径与 episode 列表] --> B[校验数据集目录]
    B --> C[LeRobotDataset 读取 control 字段]
    C --> D{向量长度}
    D -->|24| E[直接作为控制向量]
    D -->|28| F[6D 旋转表示转回四元数表示]
    D -->|其他| G[记录格式错误]
    E --> H[按回放频率逐帧 PUB]
    F --> H
    H --> I[订阅端接收并执行控制]
    J[停止请求] --> H
    H --> K[关闭回放 socket 与 worker 状态]
```

Web 回放 worker 本身只负责加载与发布控制，不在 `DatasetReplayWorker` 中创建 `Robot` 对象。它会绑定 TCP 与 IPC PUB endpoint，向订阅端发布 `start` 和 `body_ctl` 消息，并在序列末尾自动循环。运行前要确认真机或仿真订阅端连接到了对应 PUB endpoint，且没有其他进程占用相同 bind 地址。

### 7.2 命令行真机回放

1. 载入数据集元信息，检查 episode 索引范围。
2. 读取所选 episode 的 `control`，并将 6D 旋转表示转换回项目控制器使用的位姿表示。
3. 初始化运动学、Robot 和 ROS 相机管理器。
4. 发送 `start`、`back_zero`，等待机器人准备完成。
5. 按回放周期逐帧发送控制目标。
6. 若开启 `save_data`，同步读取机器人状态与相机图像，构造新的回放记录帧。
7. 按 `loop` 配置决定是否重复整个序列。
8. 无论正常结束或 Ctrl+C，finally 中断开相机、关闭机器人并 finalize 数据集。

## 8. 模型评测完整闭环

评测把传感器观测发送给外部策略服务，再将模型输出转换成机器人控制目标。该仓库包含多个版本。Web worker 当前只允许 `v8`/`v9` 参数，而独立的 `test_real/eval_v1.py` 是另一套实现。

```mermaid
sequenceDiagram
    participant C as Web 控制台
    participant W as eval_worker
    participant T as RealEnvTester
    participant S as Robot 状态与相机
    participant M as 模型服务
    participant R as Robot 控制接口
    C->>W: 启动版本与时长
    W->>T: 初始化 tester 与评测线程
    T->>S: 读取机器人状态和 ROS 图像
    T->>M: 发送 observation
    M-->>T: 返回 action 或 action sequence
    T->>T: 解码动作并形成控制目标序列
    T->>R: 发送当前控制目标
    R->>S: 控制器执行并发布新状态
    C->>W: pause / stop_and_record / stop
    W->>T: 设置评测控制事件
    T->>T: 收尾、可选录制与保存
```

### 8.1 观测、推理与执行

1. `eval_worker` 读取 `--version` 和 `--duration`，登记 PID，并绑定用于 Web 控制请求的 ZMQ REP IPC endpoint。
2. 依据版本导入对应评测器。`test_real/eval_v1.py · RealEnvTester` 可作代码可读的评测链路参考；v8/v9 有各自的状态共享、动作序列、相机和人工介入实现。
3. 评测器采集机器人状态与相机数据，按模型输入约定组织 observation。
4. `ModelMonitor` 通过 PUSH 发送观测，通过 SUB 接收模型动作。当前 `model/model_cli.py` 默认端口为 5560/5561，而评测脚本可能使用不同配置，须以实际实例化参数为准。
5. 收到动作后，评测器解析为单步目标或动作序列，转换旋转表示，并按控制周期将控制目标送往 Robot。
6. 下一轮读取新状态和图像，继续请求推理，形成闭环。
7. 评测期间可记录观测/动作，也可通过 XR 控制暂停、人工接管或停止预测，具体能力由版本实现决定。

### 8.2 Web 评测控制

`test_real/teleop_web.py` 创建评测 worker 后，控制请求通过 `EVAL_CTRL_IPC` 请求/应答：

| API 动作 | worker 命令 | 作用 |
|---|---|---|
| 暂停/恢复 | `pause` | 设置评测器暂停事件 |
| 停止预测并开始录制 | `stop_and_record` | 停止新预测、暂停预测循环并请求开启录制 |
| 停止 worker | SIGTERM，超时可 SIGKILL | 请求进程退出并清理资源 |
| 查询状态 | `status` | 返回 worker 与 tester 可提供的运行状态 |

评测时长参数在 worker 中传给 tester 的 `duration`。各历史版本对 duration、当前步数和终止条件的含义可能不同，必须依据被选版本检查。

## 9. Web 控制台与进程生命周期

### 9.1 控制台职责

执行 `python test_real/teleop_web.py --port 8080` 启动独立 FastAPI 服务。控制台负责状态查询、启动/停止遥操作 worker、启动/暂停/停止评测 worker、管理回放 worker、展示日志及浏览数据集中的视频和 Parquet 内容。它通过子进程、PID 文件、日志文件、JSON 状态文件和 IPC 命令与 worker 协作。

`teleop/web_app.py` 是精简仪表盘页面/API，提供 `/`、`/api/status` 和 `/health`。独立启动例子见 `teleop/run_dashboard_only.py`，它不创建遥操作、回放或评测控制端点，不能与 `test_real/teleop_web.py` 的完整控制台混为一谈。

### 9.2 进程与状态文件

| 协调对象 | 协调方式 | 代码 |
|---|---|---|
| 遥操作 worker | PID 文件、SIGTERM，必要时 SIGKILL | `teleop/supervisor.py` |
| 评测 worker | PID 文件、SIGTERM，IPC 命令控制暂停/停止预测 | `teleop/eval_supervisor.py`、`teleop/eval_worker.py` |
| 录制任务 | 后台线程/进程、JSON 任务状态、临时 pickle 帧文件 | `teleop/recording_pool.py` |
| 数据集回放 | Web 进程内的单例后台线程与 stop event | `teleop/replay_worker.py` |
| Web 页面状态 | 共享状态对象或查询 API | `teleop/dashboard_state.py`、`test_real/teleop_web.py` |

## 10. MuJoCo 仿真完整流程

### 10.1 单环境控制步骤

`envs/env.py · RobotController.step` 的主要动作路径如下：

1. 输入 `action`。delta 模式先将增量动作应用到当前目标，absolute 模式直接替换目标。
2. 从目标中取出双臂末端位置、姿态和夹爪命令。
3. 从 MuJoCo `qpos` 读取当前双臂关节位置。
4. 对左右臂分别求 IK，按当前求解器实现选解并进行关节命令平滑。
5. 构造 MuJoCo actuator 控制向量并执行夹爪驱动。
6. 检查指尖与物体的接触，根据抓取条件建立或释放刚性绑定。
7. 执行 MuJoCo 环境步进，取得相机图像、状态、reward 和 done 信息。
8. 按仿真代码的目标位置规则计算 success 标记，并可把帧加入数据集写入器。

这里的仿真抓取通过接触检测和绑定对象控制实现，和真机夹爪的机械接触/摩擦抓取并不等价。仿真成功判定也由当前示例中的位置阈值定义，不应泛化成整个项目的任务成功标准。

### 10.2 并行仿真

`envs/eval.py · ParallelSimManager` 为每个环境创建独立进程和 action 队列，共用结果队列。主进程向指定环境发送 action，并按 `env_id` 取回观测；发送 reset 消息可复位环境，发送 `None` 可终止 worker。当前默认 `fork` 启动方法是 Linux 取向的实现。

### 10.3 仿真到真机的边界

仿真与真机可以共享部分状态/控制表示和运动学接口，但传感器图像、接触动力学、执行器响应、通信延迟、状态坐标系和机器人安全边界都可能不同。仿真通过只说明选定的代码路径可执行，不等同于真实机器人验证。

## 11. 停止、保存与异常收尾

### 11.1 遥操作正常退出

`teleop/teleop.py` 在 finally 中断开 ROS 相机、关闭 Robot、清除 PID 登记，等待后台录制任务完成，并按配置保存残余帧和 finalize 数据集。Web worker 通过 SIGTERM 触发退出标志，使主循环跳出后进入同一 finally 路径。

### 11.2 回放与评测退出

命令行真机回放在 finally 中断开相机、关闭 Robot，并 finalize 可选数据集。评测 tester 的 `stop()` 负责停止共享运行状态、录制和各线程；Web eval worker 注册信号处理逻辑并通过控制事件协调 tester。强制 SIGKILL 无法执行 Python finally 清理，因此运行状态异常时应检查残留进程和未完成的数据文件。

### 11.3 仿真退出

并行仿真 manager 向各 action 队列发送退出哨兵并 join worker。单环境的 `RobotController.cleanup()` 负责释放 GLFW 资源；调用端应确保在结束时调用。

## 12. 测试、工具脚本与历史实验索引

### 12.1 自动化测试与硬件试验

`tests/` 同时包含软件单元测试和依赖相机、机器人、XR 或 ROS 的硬件/集成试验。文件名以 `test_` 开头不必然代表可在无硬件环境运行，执行前应检查其设备、网络和数据集依赖。`scripts/check_env.py`、`scripts/render_smoke.py` 等属于环境检查或仿真冒烟入口，具体可用性以当前工作区文件为准。

### 12.2 历史评测脚本

`test_real/test_eval_robot_v2.py` 至 `test_eval_robot_v9.py`、若干 `*_relative.py`、`*_delta.py`、`*_25hz.py` 等文件记录了不同实验配置和实现迭代。它们适合对照算法、频率和数据处理变化，不应在没有逐文件对比的情况下从文件名推断版本间完整继承关系。

### 12.3 辅助脚本类别

| 类别 | 目录/文件示例 |
|---|---|
| XR/坐标变换试验 | `tests/test_pico.py`、`utils/xr_transform.py`、`utils/xr_rel.py` |
| 相机与图像 | `tests/test_zed.py`、`tests/test_realsense.py`、`tests/test_orbbec.py`、`camera/` |
| ZMQ 与网络 | `tests/zmq/`、`tests/test_benchmark_network.py`、`utils/network_utils.py` |
| 运动学与轨迹 | `tests/test_ik.py`、`tests/test_velocity.py`、`utils/waypoint_extraction.py` |
| 数据集读取与处理 | `tests/dataset/`、`utils/data_prepare/`、`utils/read_motion.py` |
| mock 模型与服务 | `test_real/mock_model_server.py`、`test_real/mock_vla_signal_pub.py` |
| 机器人模型资产转换 | `assets/*/urdf_to_yaml.py`、`gene_stl_bin.py`、`gene_urdf.py` |

## 13. 关键接口和配置速查

| 用途 | 当前源码配置/接口 | 注意事项 |
|---|---|---|
| 真机主控制端点 | `config/constants.py · ROBOT_CONTROL_SERVER_ADDR`，默认 `tcp://192.168.2.100:8848` | 地址为仓库默认值，部署环境可不同 |
| 真机副控制端点 | `ROBOT_CONTROL_SECONDARY_SERVER_ADDR`，默认端口 8849 | 与本机模型服务端口可能重号，但主机不同 |
| 机器人状态端口 | 默认右臂 5555、左臂 5565 | transport 可配置为 TCP 或 IPC |
| 模型通信端口 | `MODEL_OBS_PORT=8849`、`MODEL_ACTION_PORT=8850` | `model_cli.py` 默认参数与全局常量存在差异，实例参数优先 |
| 遥操作周期 | `teleop/teleop.py · CONTROL_FREQ=10` Hz | 特定脚本版本可能不同 |
| Robot 发送线程间隔 | `robot/robot.py · send_interval=0.005` 秒 | 目标 200 Hz，实际受调度影响 |
| Web 回放频率 | `TELEOP_REPLAY_HZ`，默认 10 Hz | Web worker 发布控制的周期 |
| XR 相机话题 | `/phi/camera/{head,left_arm,right_arm}/...` | 话题名和深度图编码按相机系统配置 |
| Web 评测 IPC | `EVAL_CTRL_IPC`，默认 `ipc:///tmp/teleop_eval_ctrl` | Linux IPC 地址 |
| Web 遥操作数据目录 | `test_real/teleop_web.py · DATA_ROOT`，默认为仓库根目录 `real_robot_data` | 采集脚本也可使用自己的目录配置 |

## 14. 术语题注

下表解释本文使用的主要专业术语。括号中的英文是常见原词或缩写，代码名只用于定位实现。

| 术语 | 详细解释 |
|---|---|
| 遥操作（Teleoperation） | 操作者通过远端输入设备控制机器人运动的方式。这里主要指 XR 手柄姿态经坐标变换和运动学求解后控制机器人。 |
| 观测（Observation） | 策略或评测器在某一时刻接收的输入数据，通常由图像、机器人状态和任务信息组成。不同模型的字段和图像布局可不同。 |
| 状态（State） | 系统对当前机器人构型或环境变量的表示。真机状态通常来自传感器/控制器，仿真状态来自物理引擎。 |
| 控制目标（Control Target） | 控制器希望机器人到达的目标量，例如末端位姿或关节目标。它描述期望值，不一定等于机器人当前实际值。 |
| 动作（Action） | 策略输出或数据集监督标签。动作可以是绝对目标、增量、速度、关节命令或多步序列，必须结合接口契约判断。 |
| Episode（回合） | 一段被作为单个任务片段管理的数据序列，通常有起点、终点和任务标签。LeRobot 将帧组织到 episode 中。 |
| 增量动作（Delta Action） | 表示两个状态或目标之间变化的动作参数。旋转部分应使用相对旋转组合，不能简单对四元数逐元素相减。 |
| 笛卡尔空间（Cartesian Space） | 用三维位置和姿态描述末端执行器的空间。 |
| 关节空间（Joint Space） | 用各关节的位置、速度或力矩描述机器人构型。 |
| 末端执行器（End Effector） | 机械臂末端用于与环境交互的部分，可为夹爪或工具。 |
| 夹爪开度（Gripper Aperture） | 描述夹爪指尖间距或开合位置的量。具体数值范围和方向依赖机器人接口定义。 |
| 夹爪开度速率控制（Gripper Aperture Rate Control） | 输入决定夹爪开度变化速度，再随时间更新开度目标。实现中可能出现积分运算，但“积分”是数值更新手段，不是该控制方式的名称。 |
| 坐标变换（Coordinate Transform） | 将位置和姿态从一个参考坐标系表达转换到另一个坐标系表达，要求明确源系、目标系和变换方向。 |
| 正运动学（FK） | 根据关节变量和机器人几何模型计算末端位姿。 |
| 逆运动学（IK） | 根据末端目标位姿计算一组可实现该目标的关节变量。通常可能有多个解，也可能无解。 |
| 关节限位（Joint Limits） | 关节允许的位置范围。IK 结果或控制命令需要满足机器人模型和硬件规定的限位。 |
| 四元数（Quaternion） | 表示三维旋转的四维参数形式。wxyz 与 xyzw 是不同分量顺序，不能在接口之间不经转换地互换。 |
| 6D 旋转表示（6D Rotation Representation） | 从旋转矩阵中取两列构成的连续参数化，常用于神经网络回归旋转。它不是 6 个独立旋转角。 |
| 速率控制（Rate Control） | 输入设定被控量变化的速率。控制量本身需通过时间累积更新。 |
| 离合（Clutching） | 遥操作中暂时解除输入设备与机器人目标的直接映射，并重新设定映射基准。 |
| ZMQ socket pattern | ZeroMQ 定义的套接字通信模式，例如 PUB/SUB、PUSH/PULL、REQ/REP、DEALER/ROUTER；各模式的连接关系和消息语义不同。 |
| 高水位（High Water Mark, HWM） | ZMQ 套接字可积压消息数的配置上限。达到上限后的行为取决于 socket 类型和配置。 |
| 最新值语义（Latest-Value Semantics） | 消费端更关心最新状态而非处理每条历史消息。ZMQ `CONFLATE` 可实现类似效果，但可能覆盖中间消息。 |
| 有界队列（Bounded Queue） | 容量有上限的队列。队列满时必须阻塞、拒绝新消息或丢弃消息，策略需由代码确认。 |
| ROS 2 话题（Topic） | ROS 2 发布/订阅通信通道，消息类型和 QoS 配置决定数据形式与传递行为。 |
| LeRobot 数据集 | Hugging Face LeRobot 使用的数据组织与读写格式，通常将时序字段存入 Parquet、图像存为视频并附带元数据。 |
| Parquet | 面向分析的列式文件格式，适合存储结构化帧数据。 |
| 元数据（Metadata） | 描述数据集结构、特征、帧数、episode 数和统计信息的数据。 |
| MuJoCo | 用于机器人和多体动力学模拟的物理引擎。本仓库通过模型资产构建仿真环境并渲染相机观测。 |
| URDF | ROS 生态常见的机器人连杆、关节和几何描述格式。 |
| MJCF | MuJoCo 原生 XML 模型描述格式，定义物体、关节、执行器、传感器和仿真参数等。 |
| IPC（Inter-Process Communication） | 进程间通信。本项目的 Web worker 控制和本机 ZMQ 通信可使用 Unix domain socket 地址。 |
| PID 文件 | 保存进程标识符的文件，供控制台查询 worker 状态或发送停止信号。它不能代替进程健康检查和错误日志。 |
| Stub（测试替身） | 以简化实现替代外部依赖的组件，用于隔离测试。Stub 可验证接口调用，不代表真实硬件行为。 |
| 伪彩色（Pseudocolor） | 把单通道数值映射成彩色图以便观察。色彩映射会改变数值表达，不能直接当作原始深度测量使用。 |
| 等比补边（Letterbox） | 保持原图宽高比，通过边缘填充后缩放到目标尺寸，减少几何形变。 |
| Episode 成功标记（Success Label） | 对任务片段或帧的成功属性进行标注。它可能由人工或调用端设置，是否自动计算必须看具体实现。 |

## 15. 代码锚点索引

| 流程 | 入口/关键函数 |
|---|---|
| 遥操作初始化与主循环 | `teleop/teleop.py · main` |
| XR 到控制目标 | `utils/teleop_utils.py · get_action`、`hand_relative_to_waist` |
| 相对动作数学 | `utils/action_delta.py · compute_action`、`apply_action_to_state`、`compute_action_6d` |
| 机器人状态与控制 | `robot/robot.py · Robot.get_state`、`send_body_control`、`ControlSenderThread` |
| ZMQ 状态订阅 | `robot/state_subscriber.py · ArmStateSubscriber` |
| 数据帧与数据保存 | `utils/recording_utils.py · build_frame_data_from_ros_images`、`utils/data_saver.py · DataSaver` |
| 后台录制任务 | `teleop/recording_pool.py · BackgroundRecordingSaver`、`submit_save_process` |
| Web 控制台 | `test_real/teleop_web.py · create_console_app` |
| 遥操作 worker 管理 | `teleop/supervisor.py · stop_teleop_worker` |
| 评测 worker 控制 | `teleop/eval_worker.py · main`、`test_real/eval_v1.py · RealEnvTester.run` |
| 评测模型通信 | `model/model_cli.py · ModelMonitor`；各评测版本也可能内嵌或使用 `model_cli_v2.py` |
| Web 数据集回放 | `teleop/replay_worker.py · DatasetReplayWorker` |
| 命令行真机回放 | `test_real/replay.py · main` |
| MuJoCo 单环境 | `envs/env.py · RobotController.step` |
| 并行 MuJoCo | `envs/eval.py · ParallelSimManager` |
| IK/FK 求解 | `IK/mink_IK.py · inverse_kinematics_from_xyz_wxyz`、`forward_kinematics_xyz_quat` |

---

本文用于解释源码流程。执行真机操作前，应以实际部署配置、对应机器人手册和目标入口的当前代码为准。

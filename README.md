# robosim

面向双臂/人形机器人的**遥操作（teleoperation）数据采集**与**模仿学习（imitation learning）评测**系统，附 **MuJoCo 纯仿真**验证环境。

> 训练代码不在本仓库。本仓库覆盖「采集 → 数据 → 评测 → 仿真」全链路。

## 系统能力

| 流水线 | 说明 | 入口 |
|---|---|---|
| 示教采集 | 操作员佩戴 VR 设备遥操作机械臂，同步记录相机、机器人状态与控制指令，落盘为 LeRobot 标准数据集 | `teleop/teleop.py` |
| 模型评测 | 训练好的 VLA（Vision-Language-Action）模型接收观测、输出动作，经同一套通信层反向控制机器人 | `test_real/eval_v1.py` 等 |
| 纯仿真验证 | 在 MuJoCo 中构建虚拟机器人，不依赖真机与 VR 硬件即可验证控制逻辑与数据管线 | `scripts/run_sim_demo.sh` |

## 架构概览

```
VR 设备 ──关节位姿──▶ 遥操作主循环 ──末端目标──▶ 微分 IK ──▶ 机器人通信封装
                                                        │ DEALER :8848/:8849
                                                        ▼
                                                  机器人控制器
                                                  状态 SUB :5555/:5565 ──▶ 通信封装 ──▶ 24 维状态
                                                  底盘/腰部 ROS2 话题 ──▶ 通信封装
```

控制与状态走**两条独立单向通道**：控制经 ZMQ DEALER 下发，状态经 ZMQ SUB + ROS 2 话题订阅。完整拓扑、端口表与 24 维状态/动作协议见 [PROJECT_GUIDE.md](PROJECT_GUIDE.md)。

## 目录结构

| 目录 | 职责 |
|---|---|
| `teleop/` | 遥操作主循环、Web 控制台、录制池、评测/回放 worker |
| `robot/` | 真机通信封装（控制下发 + 状态订阅） |
| `IK/` | 运动学求解器（mink 微分 IK + 基类/注册表） |
| `model/` | 模型推理通信客户端 |
| `envs/` | MuJoCo 仿真环境与并行仿真管理器 |
| `assets/` | 机器人模型资产（MJCF/URDF/网格）与样例数据 |
| `config/` | 全局常量（IP、端口、机型） |
| `utils/` | 数学工具、数据落盘、相机驱动 |
| `test_real/` | 真机实验与评测版本演进、mock 服务 |
| `tests/` | 单元测试与硬件调试脚本 |

## 环境要求

- **操作系统**：Ubuntu（本副本运行于 WSL2，Ubuntu 22.04）
- **Python**：3.10
- **渲染后端**：`MUJOCO_GL=egl`（WSL2 GPU 直通，已验证）
- **真机依赖**：机器人主机（默认 `192.168.2.100`）、ROS 2（底盘/腰部话题）、VR 设备 SDK（`xrobotoolkit_sdk`）

## 安装

真机/训练机（GPU）环境依赖见 [`requirements.txt`](requirements.txt)，核心版本如下：

```text
pyzmq==27.1.0
torch==2.10.0+cu126
torchvision==0.25.0+cu126
torchcodec==0.10.0+cu126
mujoco==3.5.0
mink==1.1.0
numpy==1.26.4
loguru==0.7.3
msgpack==1.1.2
websockets
```

WSL 纯仿真副本使用项目内 `.venv`（Python 3.10.12），关键包为 `mujoco 3.5.0 / mink 1.1.0 / eaik 1.2.2 / torch 2.10.0+cpu / lerobot 0.4.4`。注意 `lerobot` 会把 `numpy` 升到 2.2.6（原 requirements 为 1.26.4），冒烟测试无兼容问题。安装复现脚本见 `scripts/install_batch2.sh`。

## 配置

全局默认值在 [`config/constants.py`](config/constants.py)，关键项：

| 常量 | 默认值 | 说明 |
|---|---|---|
| `ROBOT_ADDR` | `192.168.2.100` | 机器人本体 IP |
| `ROBOT_CONTROL_SERVER_ADDR` | `tcp://192.168.2.100:8848` | 控制通道（本端 connect） |
| `ROBOT_CONTROL_SECONDARY_SERVER_ADDR` | `tcp://192.168.2.100:8849` | 副控制通道 |
| `ROBOT_STATE_TRANSPORT` | `tcp` | 状态订阅传输层（`tcp`/`ipc`） |
| `ROBOT_TYPE` | `humanoid` | `humanoid`=人形整机，`desktop_dual_arm`=桌面双臂 |
| `HEAD_MOTOR_IN_RIGHT_ARM` | `False` | 头部两电机挂载侧，决定 24 维状态 `[6:8]` 来源 |
| `MODEL_IP` / `MODEL_OBS_PORT` / `MODEL_ACTION_PORT` | `127.0.0.1` / `8849` / `8850` | VLA 推理服务通信 |

`teleop/teleop.py` 支持用环境变量覆盖默认值（优先级：环境变量 > 常量）：

```bash
TELEOP_STATE_TRANSPORT   # 状态传输层，默认取 ROBOT_STATE_TRANSPORT
TELEOP_STATE_HOST        # 状态主机，默认取 ROBOT_ADDR
TELEOP_STATE_RIGHT_PORT  # 右臂状态端口，默认 5555
TELEOP_STATE_LEFT_PORT   # 左臂状态端口，默认 5565
TELEOP_ROBOT_TYPE        # 机型，默认取 ROBOT_TYPE
TELEOP_CONTROL_MODE      # absolute=绝对方位下发，relative=增量下发
```

## 快速开始

### 纯仿真冒烟（无需硬件）

```bash
cd /home/shaw/Projects/robosim-dev

# 最小仿真闭环：3 个并行 MuJoCo 环境 + fake model，各跑 5 步
bash scripts/run_sim_demo.sh

# 环境自检（eaik / mujoco / EGL 渲染）
.venv/bin/python scripts/check_env.py

# 渲染一张机器人场景图到 outputs/
.venv/bin/python scripts/render_smoke.py
```

仿真细节与已验证/未验证清单见 [RUNBOOK.md](RUNBOOK.md)。

### 遥操作（需真机 + VR 硬件）

```bash
python teleop/teleop.py
```

VR 手柄按键：**A** 开始遥操 / 开始录制，**Y** 结束录制，**B** 丢弃，**X** 退出。控制环 10 Hz。

### 评测闭环（需模型服务）

生产环境启动顺序（详见 PROJECT_GUIDE §9）：

1. 机器人侧控制器上电（监听 ROUTER `:8848/:8849`、PUB `:5555/:5565`）
2. 相机服务 `scripts/start_camera.sh`
3. VLA 推理服务 `tests/test_serve2.py`（见 `start_model.sh`）
4. 信号控制器 `controller/model_signal_ctl.py`（见 `start_signal_ctl.sh`，tmux 管理）
5. 遥操作 worker 或评测 worker
6. Web 控制台 `teleop/web_app.py`

## 文档导航

- **PROJECT_GUIDE.md**：系统架构、24 维数据协议、五条链路、启动顺序、避坑清单、术语表
- **RUNBOOK.md**：WSL 纯仿真副本的运行说明与隔离性说明
- **CORE_AND_COMPLETE_FLOWS.md**：核心流程与端到端链路补充
- **INTERVIEW_BANK.md / INTERVIEW_VR_TELEOP.md**：面试与 VR 遥操作专题笔记

## 术语约定

本仓库使用机器人/具身智能领域标准术语（中英对照），完整术语表见 PROJECT_GUIDE 附录 A。首次阅读建议按 PROJECT_GUIDE 推荐的顺序：总览 → 数据协议 → 遥操作控制环 → 通信层 → 数据落盘 → 模型评测 → 运动学 → 纯仿真 → 全生命周期。

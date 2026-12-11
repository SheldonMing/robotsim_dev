"""机器人通信与模型服务的地址配置（集中默认值）。

这里的每一项都可以被 ``teleop/teleop.py`` 用 ``TELEOP_*`` 环境变量覆盖，
优先级：环境变量 > 本文件默认值。项目内没有 .env / dotenv，默认值就是本文件。

端点命名规则：
  *PORT（带 ``*``）   → bind 端，表示「在本机监听该端口」，供对端 connect
  *ADDR（带具体 IP）  → connect 端，表示「主动连到对端」

同一端口 8848 在两侧各有一个名字，因为一端 bind、一端 connect。
"""
from loguru import logger

# robot zmq related topic
ROBOT_CONTROL_ADDR = "tcp://*:8848"                     # 控制通道 bind 端：本机监听（与下方 SIM_ADDR 取值完全相同）
ROBOT_ADDR = "192.168.2.100"                            # 机器人本体 IP（状态订阅的主机地址）
ROBOT_CONTROL_SERVER_ADDR = "tcp://192.168.2.100:8848"  # 控制通道 connect 端：真机上的控制服务
ROBOT_CONTROL_SIM_ADDR = "tcp://*:8848"                 # 控制通道 bind 端：仿真/本地回环场景使用
ROBOT_CONTROL_SECONDARY_SERVER_ADDR = "tcp://192.168.2.100:8849"  # 副控制通道：与主通道并行下发同一份指令
ROBOT_STATE_TRANSPORT = "tcp"                           # 状态订阅传输层：tcp 连真机，ipc 走本机 Unix domain socket

HEAD_MOTOR_IN_RIGHT_ARM = False   # 头部两关节电机挂在左臂驱动板还是右臂驱动板；决定 24 维状态 [6:8] 从哪一路取

# robot type 
ROBOT_TYPE = "humanoid"           # "humanoid"=人形整机（有底盘）; "desktop_dual_arm"=桌面双臂（无底盘）

# 模型相关配置（VLA 推理服务，与控制链路无关）
MODEL_IP = "127.0.0.1"  # 替换为你的模型IP
MODEL_OBS_PORT = 8849               # 发送观测的端口
MODEL_ACTION_PORT = 8850             # 接收动作的端口


OLD_MODEl = True   # 历史开关：选择旧版模型调用路径，仅 1 处引用

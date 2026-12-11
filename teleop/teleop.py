"""
机器人遥操作控制程序（控制链路的客户端侧）

在本项目的通信拓扑中，本文件是「发起方」：
  * 控制：DEALER socket connect 到真机 8848/8849，周期性下发 24 维控制向量
  * 状态：由 robot.Robot 内部的两路 SUB 拉取，本文件只读 get_state()

功能：
1. 通过ZMQ实现控制指令发送与状态接收
2. 读取XR设备姿态数据，计算机械臂目标位姿
3. 调用逆运动学求解，控制机械臂运动
4. 采集RealSense相机图像数据并保存
5. 基于Mujoco仿真验证位姿逻辑
"""
import logging
import os
import signal
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import zmq
import numpy as np
from scipy.spatial.transform import Rotation as R
# 第三方库

# 自定义模块路径配置
ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(str(ROOT_DIR))

from IK.mink_IK import MinkIKKinematics
from utils.xr_rel import GripRelativeTracker
from utils.action_delta import (
    compute_arm_action,
    compute_action,
    apply_action_to_state,
    rot6d2origin,
    origin2rot6d,
    compute_action_6d,
)
from utils.teleop_utils import (
    sleep_to_period,
    hand_relative_to_waist,
    transform_right_hand_poses,
    transform_left_hand_poses,
    quat_multiply,
    get_action,
)
from utils.recording_utils import (
    build_frame_data_from_ros_images,
    init_data_saver as init_common_data_saver,
    save_episode_frames,
)

from test_real.collision import CollisionDetector

from robot.robot import Robot, RobotType
from teleop.recording_pool import BackgroundRecordingSaver
from teleop.ros_camera_manager import RosCameraManagerConfig, RosCameraManager
from config.constants import *

# SIGTERM / Ctrl+C：配合 Web 控制台「停止服务」走 finally 清理
_shutdown = threading.Event()


def _request_shutdown(*_args) -> None:
    """信号处理器：只置位事件标志，真正的清理在主循环的 finally 里做。

    这是异步信号安全（async-signal-safe）的写法——信号处理函数里不做 I/O、
    不加锁、不释放资源，避免在任意执行点被打断时产生竞态。
    """
    _shutdown.set()
    print("\n\033[33m收到停止信号，正在退出…\033[0m")

# ===================== 全局配置常量 =====================
# 机械臂模型路径（IK 与碰撞检测共用同一套模型）
XML_PATH = "assets/arm_0128_mink/nscene.xml"   # MJCF 场景入口：include 手臂模型 + 地面/光照/mocap target
URDF_PATH = "assets/arm_0128_mink/narm.xml"    # 实际求解用的手臂模型（6 关节，末端含 attachment_site）
ENV_PATH = "assets/wheel_robot_desktop/robot_wheel.xml"  # 整机模型：底盘 + 双臂，用于碰撞检测

# 数据保存配置
ROOT_DATA_DIR = "./real_robot_data"

# 控制参数
CONTROL_FREQ = 10  # 控制频率(Hz)：与真机驱动板的指令更新率对齐
CONTROL_INTERVAL = 1.0 / CONTROL_FREQ  # 控制周期(s)
SAFE_INIT_JOINTS = np.zeros(6)  # 安全初始关节角度

# IK求解参数
IK_PARAMS = {
    "position_cost": 0.5,       # 位置残差权重
    "orientation_cost": 0.1,    # 姿态残差权重（低于位置，位移优先）
    "lm_damping": 0.5,          # Levenberg-Marquardt 阻尼，抑制奇异位形附近的解跳变
    "base_link": "base_link",   # 运动链根节点
    "ee_link": "link6",         # 末端连杆
    "ee_site": "attachment_site"  # 末端 site（mocap target 的跟踪对象）
}

# 坐标系变换矩阵（VR 坐标系 → 机器人坐标系的轴置换）
# 说明：这两个矩阵在本文件内仅定义、未参与任何计算，属于无效配置。
# 实际使用点在 tests/test_teleop.py · transform_coordinate()。
R_CHANGE = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
R_CHANGE2 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])

IS_JOINT = False  # False=笛卡尔位姿控制，True=关节角控制

# ===================== 辅助函数 =====================
def init_kinematics() -> MinkIKKinematics:
    """初始化运动学求解器"""
    return MinkIKKinematics(
        urdf_path=URDF_PATH,
        xml_path=XML_PATH,
        **IK_PARAMS
    )

def init_collision_detector() -> CollisionDetector:
    """初始化碰撞检测器"""
    return CollisionDetector(
        urdf_path=URDF_PATH,
        xml_path=XML_PATH,
        env_path=ENV_PATH
    )

# ===================== 主程序 =====================
def main(show_pic = True, save_data=False, socket_flag=True):
    """主程序入口。

    VR 手柄按键状态机：
      A（待机时）= 开始遥操；A（遥操中）= 开始录制；
      Y = 结束本条录制 → 再按 A 保存 / 按 B 丢弃；X（待机时）= 退出。
    控制环 10Hz：读 VR 位姿 → get_action 算目标 → IK → ZMQ 下发真机。
    """
    from teleop.supervisor import register_teleop_worker_pid, unregister_teleop_worker_pid

    _shutdown.clear()
    signal.signal(signal.SIGTERM, _request_shutdown)
    signal.signal(signal.SIGINT, _request_shutdown)

    # 1. 初始化XR
    xrt.init()

    # 3. 初始化运动学求解器
    kinematics = init_kinematics()
    # 初始化机器人封装（状态订阅 + 控制下发）
    # 状态获取与 v9 保持一致：默认使用 IPC 5555/5565，可通过环境变量覆盖
    # 注意：默认值 ROBOT_STATE_TRANSPORT 实际是 "tcp"（见 config/constants.py），
    # 上面的 "IPC" 是历史注释，以常量取值为准。
    state_transport = os.environ.get("TELEOP_STATE_TRANSPORT", ROBOT_STATE_TRANSPORT).strip()
    state_host = os.environ.get("TELEOP_STATE_HOST", ROBOT_ADDR).strip()
    state_right_port = int(os.environ.get("TELEOP_STATE_RIGHT_PORT", "5555"))
    state_left_port = int(os.environ.get("TELEOP_STATE_LEFT_PORT", "5565"))
    robot_type_str = os.environ.get("TELEOP_ROBOT_TYPE", ROBOT_TYPE).strip()
    # 控制模式：absolute=直接下发 VR 解算出的绝对方位；relative=只下发相对开始时刻的增量
    teleop_control_mode = os.environ.get("TELEOP_CONTROL_MODE", "absolute").strip().lower()
    if teleop_control_mode not in ("absolute", "relative"):
        raise ValueError(
            f"Invalid TELEOP_CONTROL_MODE={teleop_control_mode}, expected 'absolute' or 'relative'"
        )
    # convert to enum
    robot_type = RobotType(robot_type_str)
    
    # DEALER 模式：本端为主动连接方，连到真机已 bind 的 8848/8849。
    # 双通道下发同一份指令，供对端做主备切换。
    robot = Robot(
        kinematics=kinematics,
        robot_type=robot_type,
        is_joint=IS_JOINT,
        control_endpoint=ROBOT_CONTROL_SERVER_ADDR,
        secondary_control_endpoint=ROBOT_CONTROL_SECONDARY_SERVER_ADDR,
        state_transport=state_transport,
        robot_ip=state_host,
        right_port=state_right_port,
        left_port=state_left_port,
        control_mode=zmq.DEALER,
    )
    logging.getLogger(__name__).info(
        "State subscriber config: transport=%s host=%s right_port=%d left_port=%d",
        state_transport,
        state_host,
        state_right_port,
        state_left_port,
    )
    logging.getLogger(__name__).info("Teleop control mode: %s", teleop_control_mode)

    # 初始化 ROS 相机管理器（只关心 topic 的“部位”，与实际 /phi/camera/* topic 对齐）
    cam_cfg = RosCameraManagerConfig(
        head_color_topic="/phi/camera/head/color/image_raw/compressed",
        head_depth_topic="/phi/camera/head/depth/image_raw/compressedDepth",
        right_arm_color_topic="/phi/camera/right_arm/color/image_raw/compressed",
        right_arm_depth_topic="/phi/camera/right_arm/depth/image_rect_raw/compressedDepth",
        left_arm_color_topic="/phi/camera/left_arm/color/image_raw/compressed",
        left_arm_depth_topic="/phi/camera/left_arm/depth/image_rect_raw/compressedDepth",
    )
    ros_cam_mgr = RosCameraManager(cam_cfg)
    ros_cam_mgr.connect()

    # collision_detector = init_collision_detector()

    # 5. 初始化数据保存器 + 后台落盘队列（按 Y 确认保存时挂起、排队写盘）
    data_saver = None
    bg_recording: BackgroundRecordingSaver | None = None
    if save_data:
        data_saver = init_common_data_saver(root_data_dir=ROOT_DATA_DIR, dataset_prefix="data")
        logging.getLogger(__name__).info("DataSaver initialized under %s", ROOT_DATA_DIR)
        bg_recording = BackgroundRecordingSaver(data_saver)
    # time.sleep(10)
    # sys.exit(0)
    # 使用机器人接口发送开始命令
    robot.send_start()

    # 使用机器人接口发送回零命令
    robot.send_back_zero()
    time.sleep(0.1)

    # 等待初始化完成
    time.sleep(2)

    # 供独立 Web 控制台检测：已进入「等待按 A」阶段
    register_teleop_worker_pid()

    start = time.perf_counter()
    start_flag = False     # 是否已进入遥操作状态
    tt = 0                 # 遗留计数器，未参与控制
    task_id = 0            # 录制条目的编号
    frames = []            # 当前条目的帧缓存
    pre_state = None       # 上一帧状态，用于算增量动作
    relative_base_control = None  # 相对模式锚点：开始时刻的控制目标
    relative_base_state = None    # 相对模式锚点：开始时刻的机器人状态
    end_flag = False
    recording_flag = False
    try:
        while True:
            if not start_flag:
                print("\033[34m等待开始，按A开始\033[0m")
            # 待机循环：轮询 A（开始）/ X（退出），均带 50ms 间隔避免空转占 CPU
            while not xrt.get_A_button() and not start_flag:
                frames = []
                if _shutdown.is_set():
                    end_flag = True
                    break
                if xrt.get_X_button():           # 按下 'q' 键
                    print("用户按下 X，stop recode")
                    end_flag = True
                    break
                time.sleep(0.05)
            if end_flag:
                break
            if not start_flag:
                # 物理按键：第一次进入 start 时也需要“松手后”再发送 together
                # 避免长按/抖动导致 together 在 A 仍处于按下态时就触发。
                while xrt.get_A_button():
                    if xrt.get_X_button():
                        end_flag = True
                        break
                    time.sleep(0.01)
                if end_flag:
                    break
                # together = 整体同步启动：一次性把当前 VR 位姿对应的目标下发，
                # 让底盘/腰部/双臂从各自当前位置同时运动到该目标，避免启动时的姿态错位。
                control = get_action(kinematics)[0]
                # TODO hard code
                # 桌面双臂机型无头部自由度，把协议中 [6]/[7] 两个槽固定为常量
                if robot_type != RobotType.HUMANOID:
                    control[6] = 0.8
                    control[7] = 0.0
                time.sleep(1)
                print("开始一起运动")
                # 使用机器人接口发送一起运动命令
                robot.send_together(control)
                time.sleep(2)
                relative_base_control = None
                relative_base_state = None
            start_flag = True
            start = time.perf_counter()
            # 并行执行 get_action 和 get_state
            # 两者无数据依赖：get_action 只读 VR，get_state 只读订阅缓存，
            # 因此可并行，缩短单周期耗时以保住 10Hz 节拍。
            with ThreadPoolExecutor(max_workers=2) as executor:
                control_future = executor.submit(get_action, kinematics)
                # 等待两个任务完成
                control, control_origin = control_future.result()
                state = robot.get_state()

            # 相对模式：以开始时刻的 (VR目标, 机器人状态) 为锚点，
            # 之后只把 VR 的增量叠加到锚点状态上，避免 VR/机器人坐标系原点不一致
            if teleop_control_mode == "relative":
                if relative_base_control is None or relative_base_state is None:
                    relative_base_control = control.copy()
                    relative_base_state = state.copy()
                control_delta = compute_action(control, relative_base_control)
                control = apply_action_to_state(relative_base_state, control_delta)

            # state[23] = control[23]
            # state[15] = control[15]
            low  = -np.pi / 4
            high =  np.pi / 4
            # if collision_detector.forward(control):
            #         print("Collision detected!")
            #         control = state

            # 限幅对象是协议下标 [6]/[7]，即头部两关节电机（腰部在 [4]/[5]）。
            # 原注释写作「腰部两关节」，与 24 维协议不符，此处按协议更正。
            control[6] = np.clip(control[6], low, high)
            control[7] = np.clip(control[7], low, high)
            # 桌面双臂机型无头部自由度，覆写为固定值
            if robot_type != RobotType.HUMANOID:
                control[6] = 0.8
                control[7] = 0.0
            
            tt += 0.001

            # 通过机器人接口发送控制命令（入队后立即返回，不阻塞控制环）
            robot.send_body_control(control)

            # 并行处理：同时计算action和处理图像（它们之间没有依赖）
            if recording_flag:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    # 提交action计算任务
                    if not IS_JOINT:
                        if pre_state is None:
                            pre_state = state.copy()
                            action_future = executor.submit(compute_action, state, pre_state)
                        else:
                            action_future = executor.submit(compute_action, state, pre_state)
                            pre_state = state.copy()
                    # 上面提交的 action_future 在本分支内从未 result()，属无效计算；
                    # 真正的动作标签由下面 6D 版本重新计算。

                    # 录制格式用 6D 旋转（28 维）：state/control 转 6D 后算增量动作
                    # 这样做的原因：四元数存在双覆盖（q 与 -q 表示同一姿态），
                    # 网络回归时会在两个等价解之间跳动；6D 表示唯一且连续，适合做回归目标。
                    state = origin2rot6d(state)
                    control = origin2rot6d(control)
                    control_origin = origin2rot6d(control_origin)
                    action = compute_action_6d(control, state)
                    # 获取 ROS 相机图像并构建帧数据
                    ros_images = ros_cam_mgr.get_images()
                    # profile build image cost
                    start = time.perf_counter()
                    frame = build_frame_data_from_ros_images(
                        ros_images,
                        state,
                        action,
                        control,
                        control_origin,
                        task_id,
                        is_teleop=True,
                        task_prefix="task",
                    )
                    end = time.perf_counter()
                    logging.getLogger(__name__).info("Build image cost: %.4f seconds", end - start)
                    frames.append(frame)
            else:
                # 不录制时只计算action
                if not IS_JOINT:
                    if pre_state is None:
                        pre_state = state.copy()
                        action = compute_action(state, pre_state)
                    else:
                        action = compute_action(state, pre_state)
                        pre_state = state.copy()
                else:
                    action = np.zeros(22)
                print("\033[34m按A开始录制，按Y保存数据，按B丢弃数据\033[0m")
            # Y = 结束本条录制，进入 保存(A)/丢弃(B) 二选一
            if xrt.get_Y_button():
                recording_flag = False
                while (not xrt.get_A_button()) or (not xrt.get_B_button()):
                    if _shutdown.is_set():
                        end_flag = True
                        break
                    if xrt.get_A_button():
                        if save_data and data_saver is not None and bg_recording is not None:
                            # 交给后台队列写盘：主循环立即恢复遥操作，避免 I/O 阻塞控制
                            bg_recording.submit_save(frames, task_id)
                            print("\033[34m已加入后台保存队列（可继续遥操作）\033[0m")
                        elif save_data and data_saver is not None:
                            save_episode_frames(data_saver, frames, mark_last_success=True)
                            print("\033[34m保存完成\033[0m")
                        task_id += 1
                        break
                    elif xrt.get_B_button():
                        print("\033[34m丢弃数据\033[0m")
                        break
                if end_flag:
                    break
                # 本条结束：清帧缓存并回到待机，相对模式锚点也重置
                frames = []
                start_flag = False
                relative_base_control = None
                relative_base_state = None
            if xrt.get_A_button():
                recording_flag = True
                print("\033[34m开始录制\033[0m")
            if _shutdown.is_set():
                end_flag = True
                break
            # 周期控制：sleep 到本周期结束，而不是固定 sleep(1/10)，
            # 这样计算耗时会被自动扣除，长期运行不会累积漂移。
            if time.perf_counter() - start < CONTROL_INTERVAL:
                # print(f"Control loop cost: {time.perf_counter() - start:.4f} seconds")
                sleep_to_period(CONTROL_INTERVAL, start)
            else:
                # print(f"Control loop cost: {time.perf_counter() - start:.4f} seconds")
                print("[Warning] Control loop over time!")  # 超时告警：本周期计算超出 100ms
            print(time.perf_counter())
    finally:
        # 释放顺序：先断外部输入（相机）→ 再停控制输出（robot）→ 最后等后台写盘，
        # 保证不会在机器人仍在运动时中断通信。
        print("Releasing cameras...")
        ros_cam_mgr.disconnect()
        # 关闭机器人接口
        robot.close()
        unregister_teleop_worker_pid()
        if bg_recording is not None:
            print("等待后台录制队列写完…")
            bg_recording.shutdown(timeout=900.0)
        if save_data and data_saver is not None and frames and bg_recording is None:
            save_episode_frames(data_saver, frames, mark_last_success=False)
        if save_data and data_saver is not None:
            data_saver.finalize()

if __name__ == "__main__":
    # 导入xrt（放在main前避免循环导入）
    global xrt
    import xrobotoolkit_sdk as xrt

    # 启动主程序
    main(show_pic=False, save_data=True, socket_flag=True)

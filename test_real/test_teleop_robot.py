"""
机器人遥操作控制程序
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
import csv
import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tqdm import tqdm
import zmq
import numpy as np
from scipy.spatial.transform import Rotation as R
from collision import CollisionDetector
# 第三方库
import lerobot
from datetime import datetime


# 自定义模块路径配置
ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(str(ROOT_DIR))

from IK.mink_IK import MinkIKKinematics
from utils.xr_rel import GripRelativeTracker
from utils.data_saver import DataSaver, ARM_FEATURES, LIBERO_FEATURES, LIBERO_ROBOT_FEATURES, LIBERO_FEATURES_JOINT # 假设ARM_FEATURES已定义
from utils.action_delta import (
    compute_arm_action,
    compute_action,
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

from robot.robot import Robot, RobotType
from teleop.recording_pool import BackgroundRecordingSaver
from teleop.ros_camera_manager import RosCameraManagerConfig, RosCameraManager
from config.constants import *

# SIGTERM / Ctrl+C：配合 Web 控制台「停止服务」走 finally 清理
_shutdown = threading.Event()


def _request_shutdown(*_args) -> None:
    _shutdown.set()
    print("\n\033[33m收到停止信号，正在退出…\033[0m")

# ===================== 全局配置常量 =====================
# 机械臂模型路径
XML_PATH = "assets/arm_0128_mink/nscene.xml"
URDF_PATH = "assets/arm_0128_mink/narm.xml"
ENV_PATH = "assets/wheel_robot_desktop/robot_wheel.xml"

# 数据保存配置
ROOT_DATA_DIR = "./real_robot_paomo_data"

# 控制参数
CONTROL_FREQ = 10  # 控制频率(Hz)
CONTROL_INTERVAL = 1.0 / CONTROL_FREQ  # 控制周期(s)
SAFE_INIT_JOINTS = np.zeros(6)  # 安全初始关节角度

# IK求解参数
IK_PARAMS = {
    "position_cost": 0.5,
    "orientation_cost": 0.1,
    "lm_damping": 0.5,
    "base_link": "base_link",
    "ee_link": "link6",
    "ee_site": "attachment_site"
}

# 坐标系变换矩阵
R_CHANGE = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
R_CHANGE2 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])

IS_JOINT = False


# ===================== 日志配置 =====================
LOG_DIR = "./logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"teleop_robot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
    ]
)
logger = logging.getLogger(__name__)


# ===================== 辅助函数 =====================
def init_kinematics() -> MinkIKKinematics:
    """初始化运动学求解器"""
    return MinkIKKinematics(
        urdf_path=URDF_PATH,
        xml_path=XML_PATH,
        **IK_PARAMS
    )

def init_data_saver() -> DataSaver:
    """初始化数据保存器"""
    saver = init_common_data_saver(root_data_dir=ROOT_DATA_DIR, dataset_prefix="data")
    logging.getLogger(__name__).info("DataSaver initialized under %s", ROOT_DATA_DIR)
    return saver

def init_collision_detector() -> CollisionDetector:
    """初始化碰撞检测器"""
    return CollisionDetector(
        urdf_path=URDF_PATH,
        xml_path=XML_PATH,
        env_path=ENV_PATH
    )

# ===================== 主程序 =====================
def main(show_pic = True, save_data=False, socket_flag=True):
    """主程序入口"""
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
    state_transport = os.environ.get("TELEOP_STATE_TRANSPORT", ROBOT_STATE_TRANSPORT).strip()
    state_host = os.environ.get("TELEOP_STATE_HOST", ROBOT_ADDR).strip()
    state_right_port = int(os.environ.get("TELEOP_STATE_RIGHT_PORT", "5555"))
    state_left_port = int(os.environ.get("TELEOP_STATE_LEFT_PORT", "5565"))
    robot_type_str = os.environ.get("TELEOP_ROBOT_TYPE", ROBOT_TYPE).strip()
    # convert to enum
    robot_type = RobotType(robot_type_str)
    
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

    collision_detector = init_collision_detector()

    # 5. 初始化数据保存器 + 后台落盘队列（按 Y 确认保存时挂起、排队写盘）
    data_saver = None
    bg_recording: BackgroundRecordingSaver | None = None
    if save_data:
        data_saver = init_data_saver()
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
    start_flag = False
    tt = 0
    task_id = 0
    frames = []
    pre_state = None
    end_flag = False
    recording_flag = False
    # A 键“抬起触发”改为锁存模式：先轮询检测边沿，再在需要处消费，避免被多处读取吞掉
    prev_a_pressed = xrt.get_A_button()
    a_release_latched = False

    def poll_a_release() -> None:
        nonlocal prev_a_pressed, a_release_latched
        cur = xrt.get_A_button()
        if prev_a_pressed and (not cur):
            a_release_latched = True
        prev_a_pressed = cur

    def consume_a_release() -> bool:
        nonlocal a_release_latched
        if a_release_latched:
            a_release_latched = False
            return True
        return False

    try:
        while True:
            # 每轮先更新一次按键边沿
            poll_a_release()
            if not start_flag:
                print("\033[34m等待开始，按A开始\033[0m")
            while not start_flag:
                poll_a_release()
                if consume_a_release():
                    break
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
                control = get_action(kinematics)[0]
                # TODO hard code
                if robot_type != RobotType.HUMANOID:
                    control[6] = 0.8
                    control[7] = 0.0
                time.sleep(1)
                print("开始一起运动")
                # 使用机器人接口发送一起运动命令
                robot.send_together(control)
                time.sleep(2)
            start_flag = True
            start = time.perf_counter()
            # 并行执行 get_action 和 get_state
            with ThreadPoolExecutor(max_workers=2) as executor:
                control_future = executor.submit(get_action, kinematics)
                # 等待两个任务完成
                control, control_origin = control_future.result()
                state = robot.get_state()
            # state[23] = control[23]
            # state[15] = control[15]
            low  = -np.pi / 4
            high =  np.pi / 4
            # if collision_detector.forward(control):
            #         print("Collision detected!")
            #         control = state

            control[6] = np.clip(control[6], low, high)
            control[7] = np.clip(control[7], low, high)
            print("control[4]:", control[4])
            control[4] = 0.4
            # head pitch position
            control[6] = 0.0
            control[7] = 0.6
            if robot_type != RobotType.HUMANOID:
                control[6] = 0.8
                control[7] = 0.0
                control[4] = 0.6
            
            tt += 0.001

            # 通过机器人接口发送控制命令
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

                    # 转换为6D pose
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
            if xrt.get_Y_button():           # 按下 'q' 键
                recording_flag = False
                while (not xrt.get_A_button()) or (not xrt.get_B_button()):
                    poll_a_release()
                    if _shutdown.is_set():
                        end_flag = True
                        break
                    if consume_a_release():
                        if not frames:
                            print("\033[33m当前录制为空（0帧），跳过保存\033[0m")
                        elif save_data and data_saver is not None and bg_recording is not None:
                            job_id = bg_recording.submit_save(frames, task_id)
                            print(
                                f"\033[34m已加入后台保存队列（可继续遥操作） job_id={job_id}, frames={len(frames)}\033[0m"
                            )
                        elif save_data and data_saver is not None:
                            save_episode_frames(data_saver, frames, mark_last_success=True)
                            print(f"\033[34m保存完成 frames={len(frames)}\033[0m")
                        task_id += 1
                        break
                    elif xrt.get_B_button():
                        print("\033[34m丢弃数据\033[0m")
                        break
                if end_flag:
                    break
                frames = []
                start_flag = False
            if consume_a_release():
                recording_flag = True
                print("\033[34m开始录制\033[0m")
            if _shutdown.is_set():
                end_flag = True
                break
            if time.perf_counter() - start < CONTROL_INTERVAL:
                # print(f"Control loop cost: {time.perf_counter() - start:.4f} seconds")
                sleep_to_period(CONTROL_INTERVAL, start)
            else:
                # print(f"Control loop cost: {time.perf_counter() - start:.4f} seconds")
                print("[Warning] Control loop over time!")
            print(time.perf_counter())
    finally:
        # 释放相机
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
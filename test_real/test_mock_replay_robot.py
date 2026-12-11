"""
机器人遥操作控制程序
功能：
1. 通过ZMQ实现控制指令发送与状态接收
2. 读取XR设备姿态数据，计算机械臂目标位姿
3. 调用逆运动学求解，控制机械臂运动
4. 采集RealSense相机图像数据并保存
5. 基于Mujoco仿真验证位姿逻辑
"""
import os
import sys
import time
import csv
import json
import queue
import threading
from datetime import datetime
from pathlib import Path

import cv2
import zmq
import numpy as np
import mujoco
import mujoco.viewer
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

# 第三方库
import lerobot

# 自定义模块路径配置
ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(str(ROOT_DIR))

from IK.mink_IK import MinkIKKinematics
from utils.xr_rel import GripRelativeTracker
from utils.data_saver import DataSaver, ARM_FEATURES, LIBERO_FEATURES, LIBERO_ROBOT_FEATURES  # 假设ARM_FEATURES已定义
from utils.action_delta import compute_arm_action, compute_action, apply_action_to_state, rot6d2origin
from utils.camera.realsense import (
    resize_pad_square,
    list_realsense_devices,
    realsense_send_loop,
    MultiRealsenseSubscriber,
    BASE_ZMQ_PORT,
    SEND_FPS
)
from utils.camera.zed import ZEDSubscriber
from state_subscriber import ArmStateSubscriber
from collision import CollisionDetector
from utils.waypoint_extraction import split_dp_reconstruct

# ===================== 全局配置常量 =====================
# 机械臂模型路径
XML_PATH = "assets/arm_mink/nscene.xml"
URDF_PATH = "assets/arm_mink/arm.urdf"
ENV_PATH = "assets/wheel_robot_desktop/robot_wheel.xml"

# ZMQ网络配置
STATE_SUB_ADDR = "tcp://192.168.200.20:5555"
CONTROL_PUB_ADDR = "tcp://0.0.0.0:8848"
ACTION_REQ_ADDR = "tcp://192.168.200.20:5558"

# 数据保存配置
ROOT_DATA_DIR = "./real_robot_data"
TIME_FORMAT = "%Y%m%d_%H%M%S"

# 控制参数
CONTROL_FREQ = 10  # 控制频率(Hz)
CONTROL_INTERVAL = 1.0 / CONTROL_FREQ  # 控制周期(s)
SAFE_INIT_JOINTS = np.zeros(6)  # 安全初始关节角度
NO_HARDWARE_MODE = True

# IK求解参数
IK_PARAMS = {
    "position_cost": 0.5,
    "orientation_cost": 0.1,
    "lm_damping": 0.3,
    "base_link": "base_link",
    "ee_link": "link6",
    "ee_site": "attachment_site"
}

# 坐标系变换矩阵
R_CHANGE = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
R_CHANGE2 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])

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

def init_realsense_cameras() -> tuple:
    """初始化RealSense相机"""
    # 1. 检测相机
    camera_serials = list_realsense_devices()
    if not camera_serials:
        print("[Error] No RealSense cameras detected!")
        sys.exit(1)

    # 2. 分配端口并启动发送线程
    serial_port_map = {}
    threads = []
    for idx, serial in enumerate(camera_serials):
        port = BASE_ZMQ_PORT + idx
        serial_port_map[serial] = port
        
        t = threading.Thread(
            target=realsense_send_loop,
            args=(serial, port, SEND_FPS),
            daemon=True
        )
        t.start()
        threads.append(t)

    # 3. 等待线程启动
    time.sleep(1)
    
    # 4. 创建订阅器
    subscriber = MultiRealsenseSubscriber(serial_port_map)
    return subscriber, serial_port_map, threads

def init_data_saver() -> DataSaver:
    """初始化数据保存器"""
    os.makedirs(ROOT_DATA_DIR, exist_ok=True)
    timestamp = datetime.now().strftime(TIME_FORMAT)
    save_path = os.path.join(ROOT_DATA_DIR, f"data_{timestamp}")
    return DataSaver(dataset_path=save_path, features=LIBERO_ROBOT_FEATURES)

def init_control_pub():
    host = "127.0.0.1"
    teleop_port = 8847
    zmq_context = zmq.Context()
    pub_socket = zmq_context.socket(zmq.PUB)
    
    teleop_address = f"tcp://{host}:{teleop_port}"
    teleop_address = f"ipc:///tmp/teleop_8848"
    teleop_address = f"tcp://0.0.0.0:{teleop_port}"
    
    pub_socket.bind(teleop_address)
    return pub_socket

def send_start_confirmation():
    """发送开始确认指令到服务端"""
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.connect(ACTION_REQ_ADDR)
    sock.setsockopt(zmq.RCVTIMEO, 5000)

    try:
        start_msg = {"command": "start"}
        sock.send(json.dumps(start_msg).encode('utf-8'))
        
        response = sock.recv()
        result = json.loads(response.decode('utf-8'))
        if result.get('status') == 'ok':
            print("✓ Server confirmed start")
        else:
            print(f"⚠ Start confirmation failed: {result.get('message', 'unknown')}")
    except zmq.Again:
        print("[Error] Timeout receiving start response")
    except json.JSONDecodeError as e:
        print(f"[Error] Failed to parse start response: {e}")
    finally:
        sock.close()
        ctx.term()

def sleep_to_period(period_sec, start_time):
    """
    period_sec: 目标周期（秒），如 0.03 表示 30ms
    start_time: 循环开始时间（time.perf_counter()）
    """
    elapsed = time.perf_counter() - start_time
    if elapsed < period_sec:
        time.sleep(period_sec - elapsed)
        
def hand_relative_to_waist(p_waist, q_waist, p_hand, q_hand):
    """
    计算手部在腹部局部坐标系下的位姿
    :param p_waist: 腹部位置 (3,)
    :param q_waist: 腹部四元数 (4,)
    :param p_hand: 手部位置 (3,)
    :param q_hand: 手部四元数 (4,)
    :return: 手部在腹部坐标系下的 xyz + quat
    """
    p_b = np.eye(4)
    p_b[:3, :3] = R.from_quat(q_waist).as_matrix()
    p_b[:3, 3] = p_waist

    p_a = np.eye(4)
    p_a[:3, :3] = R.from_quat(q_hand).as_matrix()
    p_a[:3, 3] = p_hand

    t_b_a = np.linalg.inv(p_b) @ p_a
    q_hand_rel = R.from_matrix(t_b_a[:3, :3]).as_quat()
    p_hand_rel = t_b_a[:3, 3]
    # p_hand_rel[1] -= 0.15
    # ratio
    # ratio = 0.9
    # p_hand_rel *= ratio

    return p_hand_rel, q_hand_rel, t_b_a

def transform_right_hand_poses(right_hand_diff_rot, original_quat, quat_format="xyzw"):
    """
    同步处理XYZ位移和四元数的坐标变换（X→Y、Y→Z、Z→X），输出完整的right_hand_poses
    :param right_hand_diff_rot: 源XYZ位移，格式 [x, y, z]
    :param original_quat: 源四元数，格式与quat_format一致（默认xyzw）
    :param quat_format: 四元数格式，"xyzw"（机器人常用）或"wxyz"（数学常用）
    :return: right_hand_poses，格式 [变换后X, 变换后Y, 变换后Z, 变换后x, 变换后y, 变换后z, 变换后w]
    """
    # ---------------------- 第一步：处理XYZ位移变换 ----------------------
    x1, y1, z1 = right_hand_diff_rot

    target_xyz = np.array([
        y1,  # 目标X = 源Y
        z1,  # 目标Y = 源Z
        x1   # 目标Z = 源X
    ], dtype=float)

    if quat_format == "xyzw":
        x_q, y_q, z_q, w_q = original_quat
        quat_xyzw = np.array([x_q, y_q, z_q, w_q])
    elif quat_format == "wxyz":
        w_q, x_q, y_q, z_q = original_quat
        quat_xyzw = np.array([x_q, y_q, z_q, w_q])
    else:
        raise ValueError("quat_format仅支持'xyzw'或'wxyz'")
    
    # 2. 源四元数 → 源旋转矩阵
    rot_source = R.from_quat(quat_xyzw)
    R_source = rot_source.as_matrix()
    
    # 3. 构建置换矩阵P（对应X→Y、Y→Z、Z→X的映射）
    P = np.array([
        [0, 1, 0],  # 目标X轴 = 源Y轴
        [0, 0, 1],  # 目标Y轴 = 源Z轴
        [1, 0, 0]   # 目标Z轴 = 源X轴
    ])
    
    # 4. 正交变换得到目标旋转矩阵
    R_target = P @ R_source @ P.T
    
    # 5. 目标旋转矩阵 → 目标四元数，并转回输入格式
    rot_target = R.from_matrix(R_target)
    quat_target_wxyz = rot_target.as_quat()  # scipy返回xyzw格式
    
    if quat_format == "xyzw":
        target_quat = np.array([
            quat_target_wxyz[0],  # x
            quat_target_wxyz[1],  # y
            quat_target_wxyz[2],  # z
            quat_target_wxyz[3]   # w
        ])
    else:
        target_quat = quat_target_wxyz

    # 归一化消除浮点误差（四元数必须为单位长度）
    target_quat = target_quat / np.linalg.norm(target_quat)
    
    # ---------------------- 第三步：拼接最终结果 ----------------------
    right_hand_poses = np.concatenate([target_xyz, target_quat])
    return right_hand_poses

def transform_left_hand_poses(right_hand_diff_rot, original_quat, quat_format="xyzw"):
    """
    同步处理XYZ位移和四元数的坐标变换（X→Y、Y→Z、Z→X），输出完整的right_hand_poses
    :param right_hand_diff_rot: 源XYZ位移，格式 [x, y, z]
    :param original_quat: 源四元数，格式与quat_format一致（默认xyzw）
    :param quat_format: 四元数格式，"xyzw"（机器人常用）或"wxyz"（数学常用）
    :return: right_hand_poses，格式 [变换后X, 变换后Y, 变换后Z, 变换后x, 变换后y, 变换后z, 变换后w]
    """
    # ---------------------- 第一步：处理XYZ位移变换 ----------------------
    x1, y1, z1 = right_hand_diff_rot

    target_xyz = np.array([
        y1,  # 目标X = 源Y
        z1,  # 目标Y = 源Z
        x1   # 目标Z = 源X
    ], dtype=float)

    if quat_format == "xyzw":
        x_q, y_q, z_q, w_q = original_quat
        quat_xyzw = np.array([x_q, y_q, z_q, w_q])
    elif quat_format == "wxyz":
        w_q, x_q, y_q, z_q = original_quat
        quat_xyzw = np.array([x_q, y_q, z_q, w_q])
    else:
        raise ValueError("quat_format仅支持'xyzw'或'wxyz'")
    
    # 2. 源四元数 → 源旋转矩阵
    rot_source = R.from_quat(quat_xyzw)
    R_source = rot_source.as_matrix()
    
    # 3. 构建置换矩阵P（对应X→Y、Y→Z、Z→X的映射）
    P = np.array([
        [0, -1, 0],  # 目标X轴 = 源Y轴
        [0, 0, 1],  # 目标Y轴 = 源Z轴
        [-1, 0, 0]   # 目标Z轴 = 源X轴
    ])
    
    # 4. 正交变换得到目标旋转矩阵
    R_target = P @ R_source @ P.T
    
    # 5. 目标旋转矩阵 → 目标四元数，并转回输入格式
    rot_target = R.from_matrix(R_target)
    quat_target_wxyz = rot_target.as_quat()  # scipy返回xyzw格式
    
    if quat_format == "xyzw":
        target_quat = np.array([
            quat_target_wxyz[0],  # x
            quat_target_wxyz[1],  # y
            quat_target_wxyz[2],  # z
            quat_target_wxyz[3]   # w
        ])
    else:
        target_quat = quat_target_wxyz

    # 归一化消除浮点误差（四元数必须为单位长度）
    target_quat = target_quat / np.linalg.norm(target_quat)
    
    # ---------------------- 第三步：拼接最终结果 ----------------------
    right_hand_poses = np.concatenate([target_xyz, target_quat])
    return right_hand_poses
def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    四元数乘法：q1 × q2
    :param q1: 四元数1，格式 [w, x, y, z]
    :param q2: 四元数2，格式 [w, x, y, z]
    :return: 乘积四元数，格式 [w, x, y, z]
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    
    # 四元数乘法公式
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    
    return np.array([x, y, z, w], dtype=np.float32)
def get_action():
    poses = xrt.get_body_joints_pose()
    body_velocities = xrt.get_body_joints_velocity()
    body_accelerations = xrt.get_body_joints_acceleration()
    imu_timestamps = xrt.get_body_joints_timestamp()
    body_timestamp = xrt.get_body_timestamp_ns()
    # poses = all_poses[frame_idx]
    spine2 = np.array(poses[6])
    spine3 = np.array(poses[9])
    left_foot = np.array(poses[10])
    right_foot = np.array(poses[11])
    head = np.array(poses[15])
    left_hand = np.array(poses[22])  # [x,y,z,qx,qy,qz,qw]
    right_hand = np.array(poses[23]) # [x,y,z,qx,qy,qz,qw]
    ng_flag = False

    # 如果right_hand的quat全0，则修改quat
    if np.all(right_hand[3:] == 0):
        right_hand[3:] = [0, 0, 0, 1]
        ng_flag = True
    
    # 如果left_hand的quat全0，则修改quat
    if np.all(left_hand[3:] == 0):
        left_hand[3:] = [0, 0, 0, 1]
        ng_flag = True
        
    # 如果spine3的quat全0，则修改quat
    if np.all(spine3[3:] == 0):
        spine3[3:] = [0, 0, 0, 1]
        ng_flag = True
    
    # 如果spine2的quat全0，则修改quat
    if np.all(spine2[3:] == 0):
        spine2[3:] = [0, 0, 0, 1]
        ng_flag = True
        
    # 如果head的quat全0，则修改quat
    if np.all(head[3:] == 0):
        head[3:] = [0, 0, 0, 1]
        ng_flag = True

    right_hand_diff_rot, right_hand_diff_quat, _ = hand_relative_to_waist(spine3[:3], spine3[3:], right_hand[:3], right_hand[3:])
    right_hand_transformed_poses = transform_right_hand_poses(right_hand_diff_rot, right_hand_diff_quat, quat_format="xyzw")
    right_hand_diff_quat = quat_multiply(right_hand_transformed_poses[3:], np.array([0, 0, -0.707, 0.707]))

    right_hand_poses = np.array([
        right_hand_diff_rot[1],  # y分量
        right_hand_diff_rot[2] ,  # z分量
        right_hand_diff_rot[0] ,  # x分量（无OFFSET，因为HAND_OFFSET=0）
        right_hand_diff_quat[3], right_hand_diff_quat[0], right_hand_diff_quat[1], right_hand_diff_quat[2]
    ], dtype=float)
    
    left_hand_diff_rot, left_hand_diff_quat, _ = hand_relative_to_waist(spine3[:3], spine3[3:], left_hand[:3], left_hand[3:])
    left_hand_transformed_poses = transform_left_hand_poses(left_hand_diff_rot, left_hand_diff_quat, quat_format="xyzw")
    left_hand_diff_quat = quat_multiply(left_hand_transformed_poses[3:], np.array([0, 0, 0.707, 0.707]))

    # 左手目标（保持原逻辑）
    left_hand_poses = np.array([
        -left_hand_diff_rot[1],  # -y分量
        left_hand_diff_rot[2],   # z分量
        -left_hand_diff_rot[0],  # -x分量（无OFFSET，因为HAND_OFFSET=0）
        # 7.07e-01, 7.07e-01, 0, 0
        left_hand_diff_quat[3], left_hand_diff_quat[0], left_hand_diff_quat[1], left_hand_diff_quat[2]
    ], dtype=float)

    # ========== 5. IK求解（保留滤波逻辑） ==========
    
    # 右手IK

    # 左手IK

    # ========== 6. 构建控制指令（保留原逻辑） ==========
    right_trigger = xrt.get_right_trigger()
    left_trigger = xrt.get_left_trigger()

    # 腰部高度
    floor = np.min([left_foot[1], right_foot[1]])
    waist_height = spine2[1] - floor

    # 腰部旋转控制
    R_mat = R.from_quat([spine2[3], spine2[4], spine2[5], spine2[6]]).as_matrix()
    right = R_mat[:, 1]
    roll = np.arctan2(right[2], np.linalg.norm(right[[0, 1]]))
    rpy_spine2 = R.from_quat([spine2[3], spine2[4], spine2[5], spine2[6]]).as_euler('xyz', degrees=True)
    waist_ang = rpy_spine2[0]
    waist_rad = np.radians(waist_ang)

    # 动作指令初始化
    action = np.zeros(26)
    action[4] = 0.1  # 基础速度
    action[6] = waist_height - 0.6     # 腰部高度
    action[7] = -roll                  # 腰部滚转
    # 夹爪控制
    action[24] = action[25] = -0.04 * (1 - right_trigger)
    action[16] = action[17] = -0.04 * (1 - left_trigger)
    # 头部控制
    rpy_spine3 = R.from_quat([spine3[3], spine3[4], spine3[5], spine3[6]]).as_euler('xyz', degrees=True)
    rpy_head = R.from_quat([head[3], head[4], head[5], head[6]]).as_euler('xyz', degrees=True)
    head_rx = waist_ang - rpy_head[0]
    action[8] = (rpy_head[1] - rpy_spine3[1]) / 180 * np.pi
    action[9] = head_rx/180*np.pi
    # 俯仰角
    forward = R_mat[:, 0]
    x, y, z = forward[0], forward[1], forward[2]
    
    control_action = np.concatenate([
        action[0:4],        # base_xyz_pitch (4)
        action[6:8],        # waist_height_roll (2)
        action[8:10],       # head_action (2)
        right_hand_poses,   # (7)
        np.array([right_trigger]),
        left_hand_poses,    # (7)
        np.array([left_trigger]),
    ], axis=0)              # -> (22,)
    
    return control_action

def get_state(state_dual_arm, kinematics):
    state = np.zeros(24)
    if state_dual_arm[0] is not None:
        fk_matrix = kinematics.forward_kinematics(state_dual_arm[0]['positions'][:6])
        fk_position, fk_quaternion = kinematics.matrix_to_quaternion(fk_matrix)
        state[8:15] = np.concatenate([fk_position, fk_quaternion])
    if state_dual_arm[1] is not None:
        fk_matrix = kinematics.forward_kinematics(state_dual_arm[1]['positions'][:6])
        fk_position, fk_quaternion = kinematics.matrix_to_quaternion(fk_matrix)
        state[16:23] = np.concatenate([fk_position, fk_quaternion])

    return state


# ===================== 主程序 =====================
def main(show_pic = True, save_data=False, socket_flag=True, no_hardware=NO_HARDWARE_MODE):
    """主程序入口"""
    if not no_hardware:
        # 1. 初始化XR
        xrt.init()
    else:
        print("[Info] NO_HARDWARE_MODE=True, 跳过所有硬件资源初始化")

    # 5. 初始化zed相机
    zed_sub = None if no_hardware else ZEDSubscriber(fps=30)
    zed_frame = None

    # 3. 初始化运动学求解器
    kinematics = init_kinematics()

    collision_detector = init_collision_detector()

    pub_socket = None

    pub_socket = init_control_pub()

    # 4. 初始化RealSense相机
    rs_sub, rs_port_map, rs_threads = (None, {}, [])
    if not no_hardware:
        rs_sub, rs_port_map, rs_threads = init_realsense_cameras()
    window_names = {}
    
    if socket_flag and not no_hardware:
            context = zmq.Context()
            socket_xr = context.socket(zmq.PUB)
            socket_xr.bind("tcp://*:5300")  # 监听5300端口

    # 6. 初始化状态订阅器
    state_sub = None
    if not no_hardware:
        state_sub = ArmStateSubscriber(
            transport="ipc",
            right_port=5555,
            left_port=5565,
        )
        state_sub.start()

    # 5. 初始化数据保存器
    if save_data:
        data_saver = init_data_saver()

    if pub_socket is not None:
        start_msg = {"command": "start"}
        pub_socket.send_multipart([b"control", json.dumps(start_msg).encode("utf-8")])

    for i in range(10):
        control = np.array([
                0.0677, -0.0173, 0.0, 0.0574, 
                0.7011, -0.0051, -0.8, 0.3, 
                0, -0.3814, 0.4567, 0.7071, 0.7071, 1.2073e-17, 3e-06, 0.0, 
                -1.0476e-06, -0.3814, 0.4567, 0.7071, 0.7071, 1.2073e-17, 3e-06, 0.0])
        if pub_socket is not None:
            body_ctl_msg = {
                "command": "body_ctl",
                "data": control.tolist(),
                "timestamp": time.time()
            }
            pub_socket.send_multipart([
                    b"control",
                    json.dumps(body_ctl_msg).encode("utf-8")
                ])
        time.sleep(0.1)
    
    # while True:
    #     time.sleep(2)
    #     control = np.array([
    #             0.0677, -0.0173, 0.0, 0.0574, 
    #             0.7011, -0.0051, -0.8, 0.3, 
    #             0, -0.3814, 0.4567, 0.7071, 0.7071, 1.2073e-17, 3e-06, 0.0, 
    #             -1.0476e-06, -0.3814, 0.4567, 0.7071, 0.7071, 1.2073e-17, 3e-06, 0.0])
    #     body_ctl_msg = {
    #         "command": "body_ctl",
    #         "data": control.tolist(),
    #         "timestamp": time.time()
    #     }
    #     pub_socket.send_multipart([
    #             b"control",
    #             json.dumps(body_ctl_msg).encode("utf-8")
    #         ])
    
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset_path = r'/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260121_191404'# 左手
    dataset_path = r'/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260121_181052'# 右手
    dataset_path = r'/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260126_155244'# task
    dataset_path = r'/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260126_162418'# task
    dataset_path = r'/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260127_214656'# task
    dataset_path = r'/home/nvidia/Documents/ZED/sim/real_robot_data/pick_apple42_10hz_base'# task
    # dataset_path = r'/home/nvidia/Documents/ZED/sim/real_data/test_data_20260309_144125'# task
    dataset = LeRobotDataset(
        repo_id='replay',
        root=dataset_path,
        video_backend='pyav',
        episodes=[1]
    )
    controls = []
    state = np.array(dataset[0]['observation.state'])
    for i in tqdm(range(len(dataset))):
        # control = np.array([ 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
        # -0.1330, -0.3592, -0.0234,  0.3167,  0.9342,  0.1216,  0.0000,  0.0000,
        # -0.0107, -0.5091,  0.2522,  0.7400,  0.6709,  0.0000, -0.0050,  0.0000])
        # if i < 60:
        #     control[15] = 1
        # if i > 40:
        #     control[23] = 1
        # action = np.array(dataset[i]['action'])
        # state = np.array(dataset[i]['observation.state'])
        # control = apply_action_to_state(state, action)
        # control = np.array(dataset[i]['control'], dtype=np.float64)
        control = np.array(dataset[i]['observation.state'], dtype=np.float64)
        control = rot6d2origin(control)
        state = control.copy()
        # control = np.array((dataset[i]['observation.state']), dtype=np.float64)
        # control = np.array(dataset[i]['control'], dtype=np.float64)
        # right_control = control[8:15].copy()
        # left_control = control[16:23].copy()
        
        # left_control_angles =  kinematics.inverse_kinematics_from_xyz_wxyz(left_control[:3], left_control[3:])[0]
        # left_control_ikfk = kinematics.forward_kinematics(left_control_angles)
        # left_control_ikfk_position, left_control_ikfk_quaternion = kinematics.matrix_to_quaternion(left_control_ikfk)
        # left_control_ikfk = np.concatenate([left_control_ikfk_position, left_control_ikfk_quaternion])

        # right_control_angles =  kinematics.inverse_kinematics_from_xyz_wxyz(right_control[:3], right_control[3:])[0]
        # right_control_ikfk_matrix = kinematics.forward_kinematics(right_control_angles)
        # right_control_ikfk_position, right_control_ikfk_quaternion = kinematics.matrix_to_quaternion(right_control_ikfk_matrix)
        # right_control_ikfk = np.concatenate([right_control_ikfk_position, right_control_ikfk_quaternion])

        # control[8:15] = right_control_ikfk
        # control[16:23] = left_control_ikfk
        # 交换左右手
        # temp = control[8:15].copy()
        # control[8:15] = control[16:23].copy()
        # control[16:23] = temp.copy()
        # for j in range(1):
        #     controls.append(control.copy())
        # 加入随机噪声，只在左右手的xyz位移上加入噪声
        # noise_control = control.copy()
        # if i > 50:
        #     noise_control[23] = noise_control[15] = 1
        # noise_control[8:11] += np.random.uniform(-0.1, 0.1, 3)
        # noise_control[16:19] += np.random.uniform(-0.1, 0.1, 3)
        controls.append(control)

    start = time.perf_counter()
    start_flag = False
    tt = 0
    task_id = 0
    frames = []
    pre_state = None

    # 等待初始化完成
    time.sleep(4)
    try:
        while True:
            if not start_flag:
                print("waiting...press A to start")
            start_flag = True
            if (not no_hardware) and xrt.get_Y_button():           # 按下 'q' 键
                print("用户按下 Y，save spisode")
                task_id += 1
                start_flag = False
            start = time.perf_counter()
            tt += 1
            print(tt)
            control = controls[tt]
            if control[23] == 1 and control[15] == 1:
                print("Collision detected!")
            if state_sub is not None:
                state = get_state(state_sub.get_latest(), kinematics)
            else:
                # 无硬件模式下，用目标 control 作为当前状态近似
                state = control.copy()
            # if collision_detector.forward(control):
            #         print("Collision detected!")
            #         control = state
            if tt > len(controls)-10:
                tt = 0
            if pub_socket is not None:
                body_ctl_msg = {
                    "command": "body_ctl",
                    "data": control.tolist(),
                    "timestamp": time.time()
                }
                pub_socket.send_multipart([
                        b"control",
                        json.dumps(body_ctl_msg).encode("utf-8")
                    ])
            # print(control)
            start = time.perf_counter()
            # realsense相机数据
            if rs_sub is not None:
                all_frames = rs_sub.get_latest()
            else:
                # 无硬件模式下构造占位图像
                zero_color = np.zeros((480, 640, 3), dtype=np.uint8)
                zero_depth = np.zeros((480, 640, 3), dtype=np.uint8)
                all_frames = {
                    "335122271446": (zero_color.copy(), zero_depth.copy()),
                    "218622270068": (zero_color.copy(), zero_depth.copy()),
                }
            
            # zed相机数据
            if zed_sub is not None:
                zed_frame = zed_sub.get_latest()
            else:
                zed_frame = {
                    "left": np.zeros((720, 1280, 3), dtype=np.uint8),
                    "right": np.zeros((720, 1280, 3), dtype=np.uint8),
                    "depth": np.zeros((720, 1280), dtype=np.uint8),
                }
            
            if show_pic:
                for serial, (color, depth) in all_frames.items():
                    port = rs_port_map[serial]
                    if color is not None:
                        color_win = f"Color - {serial} (Port:{port})"
                        window_names[color_win] = True
                        cv2.imshow(color_win, color)
                    
                    if depth is not None:
                        depth_win = f"Depth - {serial} (Port:{port})"
                        window_names[depth_win] = True
                        cv2.imshow(depth_win, depth)

                if zed_frame is not None:
                    cv2.imshow("ZED_Left", zed_frame["left"])
                    cv2.imshow("ZED_Right", zed_frame["right"])
                    cv2.imshow("ZED_Depth", zed_frame["depth"])
                cv2.waitKey(1)

            if socket_flag and (not no_hardware):
                if zed_frame is not None:
                    left_frame = cv2.resize(zed_frame["left"], (1280, 720))
                    right_frame = cv2.resize(zed_frame["right"], (1280, 720))
                # if all_frames is not None:
                #     left_frame = cv2.resize(all_frames["218622270068"][0], (1280, 720))
                #     right_frame = cv2.resize(all_frames["218622270068"][0], (1280, 720))
                    
                    alpha_channel = np.ones((720, 2560), dtype=np.uint8) * 255
                    draw_pic = np.ones((720, 2560, 3), dtype=np.uint8) * 255
                    
                    draw_pic[0:720,0:1280] = left_frame
                    draw_pic[:,1280:] = right_frame
                    img_with_alpha = np.dstack((draw_pic, alpha_channel))  # RGB+Alpha (H,W,4)
                    _, buf = cv2.imencode('.jpg', img_with_alpha)
                    socket_xr.send(buf.tobytes())
            
            if pre_state is None:
                pre_state = state.copy()
                # action = compute_action(state, pre_state)
            else:

                # action = compute_action(state, pre_state)
                pre_state = state.copy()
            state_dual_arm = state_sub.get_latest() if state_sub is not None else None
            
            zed_left = resize_pad_square(zed_frame["left"], 256)
            zed_left = cv2.cvtColor(zed_left, cv2.COLOR_BGR2RGB)
            zed_right = resize_pad_square(zed_frame["right"], 256)
            zed_right = cv2.cvtColor(zed_right, cv2.COLOR_BGR2RGB)
            frames.append({
                "observation.images.head_right": zed_right,  # eye_cam2
                "observation.images.head_left": zed_left,   # eye_cam1
                "observation.images.head_depth": np.zeros((256, 256, 3)),
                "observation.images.hand_right": all_frames["335122271446"][0],   # eye_cam1
                "observation.images.hand_right_depth": all_frames["335122271446"][1],   # depth
                "observation.images.hand_left": all_frames["218622270068"][0],    # l_cam
                "observation.images.hand_left_depth": all_frames["218622270068"][1],   # depth
                "observation.state": state,
                "action": np.zeros(24),
                "control": control,
                "control_origin": np.zeros(24),
                "task": f"task_{task_id}"
            })
            sleep_to_period(0.1, start)
            if time.perf_counter() - start > 0.03:
                print(time.perf_counter() - start)
    finally:
        # 释放摄像头
        print("Releasing cameras...")
        if zed_sub is not None:
            zed_sub.close()
        if rs_sub is not None:
            rs_sub.close()
        cv2.destroyAllWindows()
        if socket_flag and (not no_hardware):
            socket_xr.close()
            context.term()
        if frames != []:
            for frame in frames:
                data_saver.add_frame(frame)
            data_saver.save_episode()
            data_saver.finalize()

if __name__ == "__main__":
    # 导入xrt（放在main前避免循环导入）
    global xrt
    import xrobotoolkit_sdk as xrt
    
    # 启动主程序
    main(show_pic=False, save_data=True, no_hardware=True)
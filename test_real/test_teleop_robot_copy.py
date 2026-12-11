"""
机器人遥操作控制程序
功能：
1. 通过ZMQ实现控制指令发送与状态接收
2. 读取XR设备姿态数据，计算机械臂目标位姿
3. 调用逆运动学求解，控制机械臂运动
4. 采集RealSense相机图像数据并保存（已注释）
5. 基于Mujoco仿真验证位姿逻辑
"""
import os
import sys
import time
# import csv
import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
# from datetime import datetime
from pathlib import Path
# from tqdm import tqdm
# import cv2
from datetime import datetime
import logging

import zmq
import numpy as np
import mujoco
import mujoco.viewer
from scipy.spatial.transform import Rotation as R
from collision import CollisionDetector
# 第三方库
# import lerobot

# 自定义模块路径配置
ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(str(ROOT_DIR))

from IK.mink_IK import MinkIKKinematics
from utils.xr_rel import GripRelativeTracker
# from utils.data_saver import DataSaver, ARM_FEATURES, LIBERO_FEATURES, LIBERO_ROBOT_FEATURES, LIBERO_FEATURES_JOINT  # 假设ARM_FEATURES已定义
from utils.action_delta import compute_arm_action, compute_action
# from utils.camera.realsense import (
#     resize_pad_square,
#     list_realsense_devices,
#     realsense_send_loop,
#     MultiRealsenseSubscriber,
#     BASE_ZMQ_PORT,
#     SEND_FPS
# )
# from utils.camera.zed import ZEDSubscriber
from state_subscriber import ArmStateSubscriber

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

# ===================== 全局配置常量 =====================
# 机械臂模型路径
XML_PATH = "assets/arm_0128_mink/nscene.xml"
URDF_PATH = "assets/arm_0128_mink/narm.xml"
ENV_PATH = "assets/wheel_robot_desktop/robot_wheel.xml"

# ZMQ网络配置
STATE_SUB_ADDR = "tcp://192.168.200.20:5555"
CONTROL_PUB_ADDR = "tcp://0.0.0.0:8848"
ACTION_REQ_ADDR = "tcp://192.168.200.20:5558"

# 数据保存配置（已注释）
# ROOT_DATA_DIR = "./real_robot_data"
# TIME_FORMAT = "%Y%m%d_%H%M%S"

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

# ===================== 辅助函数 =====================
def init_kinematics() -> MinkIKKinematics:
    """初始化运动学求解器"""
    return MinkIKKinematics(
        urdf_path=URDF_PATH,
        xml_path=XML_PATH,
        **IK_PARAMS
    )

# def init_realsense_cameras() -> tuple:
#     """初始化RealSense相机"""
#     # 1. 检测相机
#     camera_serials = list_realsense_devices()
#     if not camera_serials:
#         print("[Error] No RealSense cameras detected!")
#         sys.exit(1)
#
#     # 2. 分配端口并启动发送线程
#     serial_port_map = {}
#     threads = []
#     for idx, serial in enumerate(camera_serials):
#         port = BASE_ZMQ_PORT + idx
#         serial_port_map[serial] = port
#
#         t = threading.Thread(
#             target=realsense_send_loop,
#             args=(serial, port, SEND_FPS),
#             daemon=True
#         )
#         t.start()
#         threads.append(t)
#
#     # 3. 等待线程启动
#     time.sleep(1)
#
#     # 4. 创建订阅器
#     subscriber = MultiRealsenseSubscriber(serial_port_map)
#     return subscriber, serial_port_map, threads
#
# def init_data_saver() -> DataSaver:
#     """初始化数据保存器"""
#     os.makedirs(ROOT_DATA_DIR, exist_ok=True)
#     timestamp = datetime.now().strftime(TIME_FORMAT)
#     save_path = os.path.join(ROOT_DATA_DIR, f"data_{timestamp}")
#     return DataSaver(dataset_path=save_path, features=LIBERO_ROBOT_FEATURES)

def init_control_pub():
    host = "127.0.0.1"
    teleop_port = 8848
    zmq_context = zmq.Context()
    pub_socket = zmq_context.socket(zmq.PUB)
    
    teleop_address = f"tcp://{host}:{teleop_port}"
    teleop_address = f"tcp://0.0.0.0:8848"
    
    pub_socket.bind(teleop_address)
    return pub_socket

def init_collision_detector() -> CollisionDetector:
    """初始化碰撞检测器"""
    return CollisionDetector(
        urdf_path=URDF_PATH,
        xml_path=XML_PATH,
        env_path=ENV_PATH
    )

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
def get_action(kinematics):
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
    
    R_mat = R.from_quat([spine2[3], spine2[4], spine2[5], spine2[6]]).as_matrix()
    forward = R_mat[:, 0]
    x, y, z = forward[0], forward[1], forward[2]

    # ========== 关键修正：区分前后方向的Pitch计算 ==========
    # 步骤1：计算基础垂直仰角（-π/2 ~ π/2）
    elevation = np.arctan2(-z, np.linalg.norm([x, y]))

    # 步骤2：根据x分量符号判断前后方向，扩展Pitch到-π ~ π
    if x >= 0:
        pitch = elevation  # 前向：Pitch保持-π/2~π/2
    else:
        pitch = np.pi - elevation  # 后向：Pitch映射到π/2~3π/2（等价于-π/2~-3π/2）

    # 步骤3：归一到-π ~ π范围（消除跳转）
    pitch = np.mod(pitch + np.pi, 2 * np.pi) - np.pi

    # 动作指令初始化
    action = np.zeros(26)
    action[3] = pitch
    action[0] = spine2[2]
    action[1] = spine2[0]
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

    control_origin = control_action.copy()
    
    # ikfk
    rightcontrol = control_action[8:15]
    leftcontrol = control_action[16:23]
    rightcontrol_angles =  kinematics.inverse_kinematics_from_xyz_wxyz(rightcontrol[:3], rightcontrol[3:],init_joints = np.array([0, 0, 0, 0, 0, 0]))[0]
    leftcontrol_angles =  kinematics.inverse_kinematics_from_xyz_wxyz(leftcontrol[:3], leftcontrol[3:],init_joints = np.array([0, 0, 0, 0, 0, 0]))[0]
    rightcontrol_ikfk = kinematics.forward_kinematics_xyz_quat(rightcontrol_angles)
    leftcontrol_ikfk = kinematics.forward_kinematics_xyz_quat(leftcontrol_angles)
    control_action[8:15] = rightcontrol_ikfk.tolist()
    control_action[16:23] = leftcontrol_ikfk.tolist()

    return control_action, control_origin

def get_state(state_dual_arm, kinematics):
    if IS_JOINT:
        state = np.zeros(22)
        
        state[8:14] = state_dual_arm[0]['positions'][:6]
        state[15:21] = state_dual_arm[1]['positions'][:6]

        state[6:8] = state_dual_arm[1]['positions'][6:8]

        return state
    else:
        state = np.zeros(24)
        state[19] = state[11] = 1
        if state_dual_arm[0] is not None:
            state[8:15] = state_dual_arm[0]['cartesians']
        if state_dual_arm[1] is not None:
            state[16:23] = state_dual_arm[1]['cartesians']
        # if state_dual_arm[0] is not None:
        #     fk_matrix = kinematics.forward_kinematics(state_dual_arm[0]['positions'][:6])
        #     fk_position, fk_quaternion = kinematics.matrix_to_quaternion(fk_matrix)
        #     state[8:15] = np.concatenate([fk_position, fk_quaternion])
        # if state_dual_arm[1] is not None:
        #     fk_matrix = kinematics.forward_kinematics(state_dual_arm[1]['positions'][:6])
        #     fk_position, fk_quaternion = kinematics.matrix_to_quaternion(fk_matrix)
        #     state[16:23] = np.concatenate([fk_position, fk_quaternion])

        # state[6:8] = state_dual_arm[1]['positions'][6:8]
        state[6] = 0
        state[7] = 0
        # print(state[6:8])

        return state

# def process_frame_images(zed_frame, all_frames, state, action, control, control_origin, task_id):
#     """并行处理帧图像数据"""
#     def process_zed_left():
#         return cv2.cvtColor(resize_pad_square(zed_frame["left"], 256), cv2.COLOR_BGR2RGB)
#
#     def process_zed_right():
#         return cv2.cvtColor(resize_pad_square(zed_frame["right"], 256), cv2.COLOR_BGR2RGB)
#
#     def process_zed_depth():
#         return cv2.cvtColor(resize_pad_square(zed_frame["depth"], 256), cv2.COLOR_GRAY2RGB)
#
#     def process_hand_right():
#         return cv2.cvtColor(all_frames["335122271446"][0], cv2.COLOR_BGR2RGB)
#
#     def process_hand_right_depth():
#         return cv2.cvtColor(all_frames["335122271446"][1], cv2.COLOR_BGR2RGB)
#
#     def process_hand_left():
#         return cv2.cvtColor(all_frames["218622270068"][0], cv2.COLOR_BGR2RGB)
#
#     def process_hand_left_depth():
#         return cv2.cvtColor(all_frames["218622270068"][1], cv2.COLOR_BGR2RGB)
#
#     # 使用线程池并行处理所有图像
#     with ThreadPoolExecutor(max_workers=4) as executor:
#         futures = {
#             executor.submit(process_zed_left): "head_left",
#             executor.submit(process_zed_right): "head_right",
#             executor.submit(process_hand_right): "hand_right",
#             executor.submit(process_hand_left): "hand_left",
#             executor.submit(process_zed_depth): "head_depth",
#             executor.submit(process_hand_right_depth): "hand_right_depth",
#             executor.submit(process_hand_left_depth): "hand_left_depth",
#         }
#
#         results = {}
#         for future in as_completed(futures):
#             key = futures[future]
#             try:
#                 results[key] = future.result()
#             except Exception as e:
#                 print(f"[Error] Failed to process {key}: {e}")
#                 return None
#
#     # 构建帧数据
#     frame_data = {
#         "observation.images.head_right": results["head_right"],
#         "observation.images.head_left": results["head_left"],
#         "observation.images.head_depth": results["head_depth"],
#         "observation.images.hand_right": results["hand_right"],
#         "observation.images.hand_right_depth": results["hand_right_depth"],
#         "observation.images.hand_left": results["hand_left"],
#         "observation.images.hand_left_depth": results["hand_left_depth"],
#         "observation.state": state,
#         "action": action,
#         "control": control,
#         "control_origin": control_origin,
#         "task": f"task_{task_id}"
#     }
#     return frame_data

# ===================== XR Socket 发送线程（相机相关，已注释） =====================
# class XRSenderThread(threading.Thread):
#     """XR图像发送线程（包含图像处理、编码和发送）"""
#     def __init__(self, socket_xr: zmq.Socket, max_queue_size: int = 2, jpeg_quality: int = 70):
#         super().__init__(daemon=True)
#         self.socket_xr = socket_xr
#         self.queue = queue.Queue(maxsize=max_queue_size)
#         self.running = True
#         self.jpeg_quality = jpeg_quality
#
#     def put_frame(self, zed_frame: dict):
#         """将原始zed_frame数据放入队列（非阻塞，如果队列满则丢弃旧数据）"""
#         try:
#             self.queue.put_nowait(zed_frame)
#         except queue.Full:
#             try:
#                 self.queue.get_nowait()
#                 self.queue.put_nowait(zed_frame)
#             except queue.Empty:
#                 pass
#
#     def run(self):
#         """线程主循环：处理图像、编码并发送"""
#         while self.running:
#             try:
#                 zed_frame = self.queue.get(timeout=1.0)
#                 if zed_frame is None:
#                     break
#                 if zed_frame.get("left") is None or zed_frame.get("right") is None:
#                     continue
#                 start_t = time.time()
#                 left_frame = cv2.resize(zed_frame["left"], (1280, 720))
#                 right_frame = cv2.resize(zed_frame["right"], (1280, 720))
#                 alpha_channel = np.ones((720, 2560), dtype=np.uint8) * 255
#                 draw_pic = np.ones((720, 2560, 3), dtype=np.uint8) * 255
#                 draw_pic[0:720, 0:1280] = left_frame
#                 draw_pic[:, 1280:] = right_frame
#                 img_with_alpha = np.dstack((draw_pic, alpha_channel))
#                 _, buf = cv2.imencode('.jpg', img_with_alpha, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
#                 self.socket_xr.send(buf.tobytes())
#             except queue.Empty:
#                 continue
#             except Exception as e:
#                 print(f"[Error] XR sender thread error: {e}")
#                 time.sleep(0.01)
#
#     def stop(self):
#         self.running = False
#         self.queue.put(None)
#         self.join(timeout=1.0)

# ===================== 控制命令发送线程 =====================
class ControlSenderThread(threading.Thread):
    """控制命令发送线程"""
    def __init__(self, pub_socket: zmq.Socket, max_queue_size: int = 10):
        super().__init__(daemon=True)
        self.pub_socket = pub_socket
        self.queue = queue.Queue(maxsize=max_queue_size)
        self.running = True
        
    def put_control(self, body_ctl_msg: dict):
        """将控制命令放入队列（非阻塞，如果队列满则丢弃旧数据）"""
        try:
            self.queue.put_nowait(body_ctl_msg)
        except queue.Full:
            # 队列满时，丢弃最旧的数据，放入新数据
            try:
                self.queue.get_nowait()
                self.queue.put_nowait(body_ctl_msg)
            except queue.Empty:
                pass
    
    def run(self):
        """线程主循环：发送控制命令"""
        while self.running:
            try:
                # 从队列获取控制命令，超时1秒
                body_ctl_msg = self.queue.get(timeout=1.0)
                if body_ctl_msg is None:  # 停止信号
                    break
                start_t = time.time()
                # 在线程中发送控制命令
                # TODO enable later
                self.pub_socket.send_multipart([
                    b"control",
                    json.dumps(body_ctl_msg).encode("utf-8")
                ])
                end_t = time.time()
                logger.info(f"Send control {json.dumps(body_ctl_msg)} cost: {end_t - start_t:.4f} seconds")
                # print(f"Send control cost: {end_t - start_t:.4f} seconds")
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[Error] Control sender thread error: {e}")
                time.sleep(0.01)
    
    def stop(self):
        """停止线程"""
        self.running = False
        self.queue.put(None)  # 发送停止信号
        self.join(timeout=1.0)

# ===================== 主程序 =====================
def main(show_pic = True, save_data=False, socket_flag=True):
    """主程序入口"""
    # 1. 初始化XR
    xrt.init()

    # 3. 初始化运动学求解器
    kinematics = init_kinematics()

    # 5. 初始化zed相机（已注释）
    # zed_sub = ZEDSubscriber(fps=30)
    # zed_frame = None
    zed_sub = None
    zed_frame = None

    pub_socket = init_control_pub()
    # 创建并启动控制命令发送线程
    control_sender_thread = ControlSenderThread(pub_socket)
    control_sender_thread.start()

    collision_detector = init_collision_detector()

    # 4. 初始化RealSense相机（已注释）
    # rs_sub, rs_port_map, rs_threads = init_realsense_cameras()
    # window_names = {}
    rs_sub = None
    rs_port_map = {}
    window_names = {}

    # XR 图像发送线程（相机相关，已注释）
    xr_sender_thread = None
    # if socket_flag:
    #         context = zmq.Context()
    #         socket_xr = context.socket(zmq.PUB)
    #         socket_xr.bind("tcp://*:5300")  # 监听5300端口
    #         xr_sender_thread = XRSenderThread(socket_xr)
    #         xr_sender_thread.start()
    if socket_flag:
        context = zmq.Context()
        socket_xr = context.socket(zmq.PUB)
        socket_xr.bind("tcp://*:5300")

    # 6. 初始化状态订阅器
    state_sub = ArmStateSubscriber(
        transport="ipc",
        right_port=5555,
        left_port=5565,
    )
    state_sub.start()

    # 5. 初始化数据保存器（已注释）
    # if save_data:
    #     data_saver = init_data_saver()
    data_saver = None

    start_msg = {"command": "start"}
    # 使用线程发送开始命令
    for i in range(10):
        control_sender_thread.put_control(start_msg)
        time.sleep(0.005)

    # for i in range(1):
        # control = np.array([
        #         0.0677, -0.0173, 0.0, 0.0574, 
        #         0.7011, -0.0051, 0.8, 0, 
        #         0, -0.3814, 0.4567, 0.7071, 0.7071, 1.2073e-17, 3e-06, 0.0, 
        #         -1.0476e-06, -0.3814, 0.4567, 0.7071, 0.7071, 1.2073e-17, 3e-06, 0.0])
    body_ctl_msg = {
        "command": "back_zero",
        # "data": control.tolist(),
        "timestamp": time.time()
    }
    # 使用线程发送初始化命令
    control_sender_thread.put_control(body_ctl_msg)
    time.sleep(0.1)
    
    # 等待初始化完成
    time.sleep(2)

    start = time.perf_counter()
    start_flag = False
    tt = 0
    task_id = 0
    frames = []
    pre_state = None
    end_flag = False
    recording_flag = False
    try:
        while True:
            if not start_flag:
                print("\033[34m等待开始，按A开始\033[0m")
            while not xrt.get_A_button() and not start_flag:
                frames = []
                if xrt.get_X_button():           # 按下 'q' 键
                    print("用户按下 X，stop recode")
                    end_flag = True
                    break
                time.sleep(0.05)
            if not start_flag:
                # control = np.zeros(24)
                # control[8:15] = np.array([-0.13962, -0.51225, 0.21792, 0.72906, 0.62278, -0.17366, -0.22462])
                # start_msg = {"command": "together", "data": control.tolist(), "grab": 1, "timestamp": time.time()}
                # print("开始一起运动")
                # # 使用线程发送开始命令
                # control_sender_thread.put_control(start_msg)
                # time.sleep(2)

                # control = np.zeros(24)
                # control[8:15] = np.array([-0.13962, -0.51225, 0.21792, 0.72906, 0.62278, -0.17366, -0.22462])
                # control[16:23] = np.array([0, -0.375, 0.4613, 7.065957e-01,7.074705e-01,-1.746058e-03,1.431649e-02])
                time.sleep(2)
                control, control_origin = get_action(kinematics)
                print("control:", control)
                start_msg = {"command": "together", "data": control.tolist(), "grab": 1, "timestamp": time.time()}
                print("开始一起运动")
                # 使用线程发送开始命令
                control_sender_thread.put_control(start_msg)
                time.sleep(4)

            if end_flag:
                # data_saver.finalize()
                break
            start_flag = True
            start = time.perf_counter()
            # 并行获取 state_dual_arm（因为 get_state 需要它）
            state_dual_arm = state_sub.get_latest()
            # 并行执行 get_action 和 get_state
            with ThreadPoolExecutor(max_workers=2) as executor:
                control_future = executor.submit(get_action, kinematics)
                state_future = executor.submit(get_state, state_dual_arm, kinematics)
                # 等待两个任务完成
                control, control_origin = control_future.result()
                state = state_future.result()
            state[23] = control[23]
            state[15] = control[15]
            low  = -np.pi / 4
            high =  np.pi / 4
            # if collision_detector.forward(control):
            #         print("Collision detected!")
            #         control = state
            
            control[6] = np.clip(control[6], low, high)
            control[7] = np.clip(control[7], low, high)
            control[6] = 0.0
            control[7] = 0.9
            tt += 0.001

            body_ctl_msg = {
                "command": "body_ctl",
                "data": control.tolist(),
                "timestamp": time.time()
            }
            # 将控制命令放入队列，由线程异步发送
            # print(body_ctl_msg['timestamp'])
            control_sender_thread.put_control(body_ctl_msg)
            # realsense相机数据（已注释）
            # all_frames = rs_sub.get_latest()
            # zed相机数据（已注释）
            # zed_frame = zed_sub.get_latest()

            # 相机画面显示（已注释）
            # if show_pic:
            #     for serial, (color, depth) in all_frames.items():
            #         port = rs_port_map[serial]
            #         if color is not None:
            #             color_win = f"Color - {serial} (Port:{port})"
            #             window_names[color_win] = True
            #             cv2.imshow(color_win, color)
            #         if depth is not None:
            #             depth_win = f"Depth - {serial} (Port:{port})"
            #             window_names[depth_win] = True
            #             cv2.imshow(depth_win, depth)
            #     if zed_frame is not None:
            #         cv2.imshow("ZED_Left", zed_frame["left"])
            #         cv2.imshow("ZED_Right", zed_frame["right"])
            #         cv2.imshow("ZED_Depth", zed_frame["depth"])
            #     cv2.waitKey(1)
            #
            # if socket_flag and xr_sender_thread is not None:
            #     if zed_frame is not None:
            #         xr_sender_thread.put_frame(zed_frame)

            # 数据录制与落盘（已注释）
            # if recording_flag:
            #     with ThreadPoolExecutor(max_workers=2) as executor:
            #         if not IS_JOINT:
            #             if pre_state is None:
            #                 pre_state = state.copy()
            #                 action_future = executor.submit(compute_action, state, pre_state)
            #             else:
            #                 action_future = executor.submit(compute_action, state, pre_state)
            #                 pre_state = state.copy()
            #         images_future = executor.submit(process_frame_images, zed_frame, all_frames, state, None, control, control_origin, task_id)
            #         if not IS_JOINT:
            #             action = action_future.result()
            #         else:
            #             action = np.zeros(22)
            #         images_result = images_future.result()
            #         if images_result is not None:
            #             images_result["action"] = action
            #             frames.append(images_result)
            # else:
            if not IS_JOINT:
                if pre_state is None:
                    pre_state = state.copy()
                    action = compute_action(state, pre_state)
                else:
                    action = compute_action(state, pre_state)
                    pre_state = state.copy()
            else:
                action = np.zeros(22)
            # print("\033[34m按A开始录制，按Y保存数据，按B丢弃数据\033[0m")
            if xrt.get_Y_button():
                recording_flag = False
                while (not xrt.get_A_button()) or (not xrt.get_B_button()):
                    if xrt.get_A_button():
            #             for frame in tqdm(frames, desc="Processing Frames"):
            #                 data_saver.add_frame(frame)
            #             data_saver.save_episode()
            #             task_id += 1
            #             print("\033[34m保存完成\033[0m")
                        break
                    elif xrt.get_B_button():
            #             print("\033[34m丢弃数据\033[0m")
                        break
            #     frames = []
                start_flag = False
            if xrt.get_A_button():
                recording_flag = True
                # print("\033[34m开始录制\033[0m")
            if time.perf_counter() - start < CONTROL_INTERVAL:
                # print(f"Control loop cost: {time.perf_counter() - start:.4f} seconds")
                sleep_to_period(CONTROL_INTERVAL, start)
            else:
                # print(f"Control loop cost: {time.perf_counter() - start:.4f} seconds")
                print("[Warning] Control loop over time!")
            # print(time.perf_counter())
    finally:
        # 释放摄像头（已注释）
        # print("Releasing cameras...")
        # if zed_sub is not None:
        #     zed_sub.close()
        # if rs_sub is not None:
        #     rs_sub.close()
        # cv2.destroyAllWindows()
        # 停止控制命令发送线程
        if 'control_sender_thread' in locals():
            control_sender_thread.stop()
        if socket_flag:
            # if xr_sender_thread is not None:
            #     xr_sender_thread.stop()
            socket_xr.close()
            context.term()
        # 数据落盘（已注释）
        # if frames != []:
        #     for frame in frames:
        #         data_saver.add_frame(frame)
        #     data_saver.save_episode()
        # if data_saver is not None:
        #     data_saver.finalize()

if __name__ == "__main__":
    # 导入xrt（放在main前避免循环导入）
    global xrt
    import xrobotoolkit_sdk as xrt
    
    # 启动主程序
    main(show_pic=False, save_data=True, socket_flag=True)
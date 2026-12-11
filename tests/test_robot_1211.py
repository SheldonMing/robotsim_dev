import mujoco
import glfw
import numpy as np
import csv
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.matrix_compute import compute_relative_pose
from utils.read_motion import read_action_csv
from utils.data_saver import DataSaver
from utils.eaik_sdk import EAKinematics
from utils.action_delta import compute_action
from utils.bind import quat_mul, quat_inv, compute_relative_bind_pose, apply_relative_bind_pose
from utils.rigidbind import RigidBind
from robot.base import SimEnv
import xrobotoolkit_sdk as xrt
from scipy.spatial.transform import Rotation as R
import cv2
import time
from tqdm import tqdm
from datetime import datetime  # 推荐用时间戳字符串，更易读

# ===================== 常量定义 =====================
HAND_OFFSET = 0.0  # 你设置的偏移量为0，保留常量便于后续调整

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

# 修正旋转函数：仅旋转“手相对腰部的差值”，输入为差值的x/z分量
def rotate_point(x, y, angle_deg):
    """2D旋转函数（对齐你的映射关系，仅旋转x/z分量）"""
    angle_rad = np.radians(angle_deg)
    x_new = x * np.cos(angle_rad) - y * np.sin(angle_rad)
    y_new = x * np.sin(angle_rad) + y * np.cos(angle_rad)
    return x_new, y_new

# 新增：生成x/z平面的旋转矩阵（3D）
def get_xz_rotation_matrix(angle_deg):
    """
    生成绕Y轴旋转的3D旋转矩阵（对应x/z平面旋转）
    :param angle_deg: 旋转角度（度）
    :return: 3x3旋转矩阵
    """
    angle_rad = np.radians(angle_deg)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    # 绕Y轴旋转的3D旋转矩阵（右手定则）
    rot_mat = np.array([
        [cos_a,    0,  sin_a],
        [0,        1,     0],
        [-sin_a,   0,  cos_a]
    ])
    return rot_mat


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

def is_contcat(concats1, targets1, concats2, target2):
    targets_set1 = set(targets1)
    for i, concat in enumerate(concats1):
        if concat in targets_set1:
            if concats2[i] == target2:
                return True
    return False

# 初始化xrt
xrt.init()

frame_idx = 0
all_poses = read_action_csv("assets/body_tracking_data_dedup.csv")

# 加载仿真环境
xml_path = "assets/wheel_robot_1211/robot_wheel.xml"
env = SimEnv(xml_path, camera_names=("ground_cam", "eye_cam1",  "eye_cam2", "l_cam", "r_cam"), viewer_flag=False)
env.reset()
model = env.model
data = env.data

# 初始化GLFW
if not glfw.init():
    raise RuntimeError("Failed to initialize GLFW")
width, height = 1280, 720
cam = mujoco.MjvCamera()
opt = mujoco.MjvOption()
scene = mujoco.MjvScene(model, maxgeom=20000)
context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
mujoco.mjv_defaultCamera(cam)

# 初始化运动学求解器
urdf_path = r"assets/arm_inverse_1211/arm.urdf"
kinematics = EAKinematics(urdf_path)

ROOT_DATA_DIR = "./data"  # 数据根目录（相对路径），也可设为绝对路径如 "/home/user/data"

# 2. 自动创建根目录（避免路径不存在报错）
os.makedirs(ROOT_DATA_DIR, exist_ok=True)

# 3. 生成带时间戳的数据集路径（解决浮点数路径问题，易读易管理）
# 方式1：可读时间戳（如 "recorded_data_robot_1211_20251218_153000"）
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 年-月-日_时-分-秒
dataset_save_path = os.path.join(
    ROOT_DATA_DIR, 
    f"data_{timestamp}"  # 拼接时间戳，避免文件覆盖
)
data_saver = DataSaver(dataset_path=dataset_save_path)

# 初始化滤波缓存
left_hand_prev = None
right_hand_prev = None
right_grab = False
left_grab = False
start_flag = False
end_flag = False

# 主循环
frame_idx = 0
task_id = 0
pre_state = None
frames = []
right_bind = RigidBind(env, 26, 0)
left_bind = RigidBind(env, 18, 0)

output_csv = "control_data_state.csv"
fieldnames = [
   "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"
]
start_time = time.time()

while True:
    # print(env.data.qpos[:7])
    if not start_flag:
        print(task_id)
        print("waiting...press A to start")
    while not xrt.get_A_button() and not start_flag:
        if xrt.get_X_button():           # 按下 'q' 键
            print("用户按下 X，stop recode")
            data_saver.finalize()
            end_flag = True
            break
        time.sleep(0.05)
    if end_flag:
        break
    start_flag = True
    # ========== 1. 获取人体姿态数据 ==========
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

    # print(left_hand[:3], spine3[:3])
    # print(left_hand_poses)

    # 拆分位置和姿态
    right_target_xyz = right_hand_poses[:3]
    right_target_quat = right_hand_poses[3:]
    # right_target_xyz[1]+=0.3
    left_target_xyz = left_hand_poses[:3]
    left_target_quat = left_hand_poses[3:]
    # left_target_xyz[1]+=0.2

    # ========== 5. IK求解（保留滤波逻辑） ==========
    current_state = env.data.qpos.copy()
    
    # 右手IK
    current_right_joints = current_state[18:24]
    right_target_matrix = kinematics.quaternion_to_matrix(right_target_xyz, right_target_quat)
    right_ik_solutions = kinematics.inverse_kinematics(right_target_matrix, filter_limits=False, filter_ls=False)
    # todo client inverse
    if right_ik_solutions:
        ik_array = np.array(right_ik_solutions)
        diffs = np.linalg.norm(ik_array - current_right_joints, axis=1)
        # if np.sum(diffs) > 1.5:
        #     print("右手IK求解结果异常，使用当前关节角度")
        #     right_ik_solutions = current_right_joints
        #     ng_flag = True
        closest_idx = np.argmin(diffs)
        right_ik_solutions = ik_array[closest_idx]
        if right_hand_prev is None:
            right_hand_prev = right_ik_solutions
        right_ik_solutions = 0.2 * right_ik_solutions + 0.8 * right_hand_prev
        right_hand_prev = right_ik_solutions
    else:
        right_ik_solutions = current_right_joints
        # print("右手IK求解失败，使用当前关节角度")
        ng_flag = True

    # 左手IK
    current_left_joints = current_state[10:16]
    left_target_matrix = kinematics.quaternion_to_matrix(left_target_xyz, left_target_quat)
    left_ik_solutions = kinematics.inverse_kinematics(left_target_matrix, filter_limits=False, filter_ls=False)
    if left_ik_solutions:
        ik_array = np.array(left_ik_solutions)
        diffs = np.linalg.norm(ik_array - current_left_joints, axis=1)
        closest_idx = np.argmin(diffs)
        left_ik_solutions = ik_array[closest_idx]
        if left_hand_prev is None:
            left_hand_prev = left_ik_solutions
        left_ik_solutions = 0.2 * left_ik_solutions + 0.8 * left_hand_prev
        left_hand_prev = left_ik_solutions
    else:
        left_ik_solutions = current_left_joints
        # print("左手IK求解失败，使用当前关节角度")
        ng_flag = True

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
    action[10:16] = left_ik_solutions  # 左手关节
    action[18:24] = right_ik_solutions # 右手关节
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

    # 打印验证
    # print(f"前向向量x分量: {x:.3f} (正=朝前，负=朝后)")
    # print(f"基础仰角: {elevation:.3f} rad → 修正后Pitch: {pitch:.3f} rad ({np.degrees(pitch):.1f}°)")
    action[3] = pitch
    # 位置偏移
    action[0] = spine2[2]
    action[1] = spine2[0]

    # subject wave
    
    if not right_grab and right_trigger > 0.5 and not left_grab and is_contcat(data.contact.geom2, [32, 33], data.contact.geom1, 2):
        right_grab = True
        right_bind.bind()
    if right_trigger < 0.5 and right_grab:
        right_grab = False
        right_bind.release()
    right_bind.step()

    if not left_grab and left_trigger > 0.5 and not right_grab and is_contcat(data.contact.geom2, [23, 24], data.contact.geom1, 2):
        left_grab = True
        left_bind.bind()
    if left_trigger < 0.5 and left_grab:
        left_grab = False
        left_bind.release()

    # print(data.contact.geom2, data.contact.geom1)
    if is_contcat(data.contact.geom2, [2], data.contact.geom1, 0):
        env.data.qvel[:7] = 0
    left_bind.step()

    # if not left_grab and not right_grab and is_contcat(data.contact.geom2, [2], data.contact.geom1, )

    # ========== 8. 步进仿真 ==========
    obs, reward, done, _ = env.step(action)
    frame_idx += 1

    # save data
    control_action = np.concatenate([
        action[0:4],        # base_xyz_pitch (4)
        action[6:8],        # waist_height_roll (2)
        action[8:10],       # head_action (2)
        right_hand_poses,   # (7)
        np.array([right_trigger]),
        left_hand_poses,    # (7)
        np.array([left_trigger]),
    ], axis=0)              # -> (22,)

    if pre_state is None:
        pre_state = control_action.copy()
        action = np.zeros_like(control_action)
    else:
        action = compute_action(control_action, pre_state)
        pre_state = control_action.copy()

    # data_saver.add_frame({
    #     "observation.images.head_right": obs["rgb"][2],  # eye_cam2
    #     "observation.images.head_left": obs["rgb"][1],   # eye_cam1
    #     "observation.images.hand_right": obs["rgb"][3],   # eye_cam1
    #     "observation.images.hand_left": obs["rgb"][4],    # l_cam
    #     "observation.state": control_action,
    #     "action": action,
    #     "control": control_action,
    #     "task": f"task_{task_id}"
    # })
    row = {
        "0": right_ik_solutions[0], "1": right_ik_solutions[1],
        "2": right_ik_solutions[2], "3": right_ik_solutions[3],
        "4": right_ik_solutions[4], "5": right_ik_solutions[5],
        "6": left_ik_solutions[0], "7": left_ik_solutions[1],
        "8": left_ik_solutions[2], "9": left_ik_solutions[3],
        "10": left_ik_solutions[4], "11": left_ik_solutions[5],
    }
    # writer.writerow(row)

    frames.append({
        "observation.images.head_right": obs["rgb"][2],  # eye_cam2
        "observation.images.head_left": obs["rgb"][1],   # eye_cam1
        "observation.images.hand_right": obs["rgb"][3],   # eye_cam1
        "observation.images.hand_left": obs["rgb"][4],    # l_cam
        "observation.state": control_action,
        "action": action,
        "control": control_action,
        "task": f"task_{task_id}"
    })
    end_time = time.time()
    print(f"Frame processing time: {end_time - start_time:.4f} seconds")

    if xrt.get_Y_button():           # 按下 'q' 键
        print("用户按下 Y，save spisode")
        env.data.qpos[:7] = np.array([1, 2, 0, 1, 0, 0, 0])
        env.data.qvel = 0
        for single_frame in tqdm(frames, desc="Processing Frames"):
            data_saver.add_frame(single_frame)
        data_saver.save_episode()
        start_flag = False
        frames = []
        task_id += 1

    if xrt.get_X_button():           # 按下 'q' 键
        print("用户按下 X，stop recode")
        for single_frame in tqdm(frames, desc="Processing Frames"):
            data_saver.add_frame(single_frame)
        data_saver.save_episode()
        data_saver.finalize()
        break

    frame_idx += 1
    frame_idx = frame_idx % len(all_poses)

# 释放资源
glfw.terminate()

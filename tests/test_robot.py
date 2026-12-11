import mujoco
import glfw
import numpy as np
import csv

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.eaik_sdk import EAKinematics

from robot.base import SimEnv
from utils.matrix_compute import compute_relative_pose
# from utils.read_motion import read_motion, read_body, read_waist

import xrobotoolkit_sdk as xrt
import time
import scipy
import numpy as np
from scipy.spatial.transform import Rotation as R

xrt.init()

# positions = read_motion("assets/body_tracking_data.csv")
# body_pos = read_body("assets/body_tracking_data.csv")
# waist_angle = read_waist("assets/body_tracking_data.csv")
# num_frames = positions.shape[0]

xml_path = "assets/robot/robot_wheel.xml"  # ← 你的 MJCF 模型
env = SimEnv(xml_path, camera_names=("ground_cam", "eye_cam1",  "eye_cam2", "l_cam", "r_cam"))
env.reset()

model = env.model
data = env.data

if not glfw.init():
    raise RuntimeError("Failed to initialize GLFW")

width, height = 1280, 720
window = glfw.create_window(width, height, "MJCF Robot Viewer", None, None)
glfw.make_context_current(window)
glfw.swap_interval(1)

# Viewer 元素
cam = mujoco.MjvCamera()
opt = mujoco.MjvOption()
scene = mujoco.MjvScene(model, maxgeom=20000)
context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)

# 默认相机
mujoco.mjv_defaultCamera(cam)

urdf_path = r"/home/nvidia/Documents/ZED/sim/assets/arm_inverse_1211/arm.urdf"
    
# 初始化运动学求解器
kinematics = EAKinematics(urdf_path)

# ============================================================
# 主循环：渲染 + 控制
# ============================================================

frame_idx = 0
while not glfw.window_should_close(window):
    if frame_idx % 5 != 0:
        frame_idx += 1
        continue

    # 臂控制
    # 当前目标笛卡尔位置
    poses = xrt.get_body_joints_pose()
    spine2 = poses[6]
    spine3 = poses[9]
    left_foot = poses[10]
    right_foot = poses[11]
    head = poses[15]
    left_hand = poses[22]
    right_hand = poses[23]
    
    print(-right_hand[2], right_hand[0], right_hand[1])
    fix_right_pos = np.array([-right_hand[2]+0.25-spine3[2], right_hand[0]-0.6-spine3[0], (right_hand[1]-spine3[1])/2])
    print(fix_right_pos)
    right_hand_poses = np.array([-9.46371583e-07+fix_right_pos[2], -3.41375906e-01, 3.87391911e-01, 2.58817271e-01, 9.65926302e-01, 2.59735301e-06, 9.50701954e-07])
    # right_hand_poses = np.array([0, -0.281, 0.45667, 0.707, 0.707, 0.0, 0])
    # right_hand_poses[2], right_hand_poses[0] = right_hand_poses[0], -right_hand_poses[2]
    right_target_xyz = np.array(right_hand_poses[:3], dtype=float)
    right_target_quat = np.array(right_hand_poses[3:], dtype=float)
    # right_target_xyz, right_target_quat = compute_relative_pose(spine2[:3], spine2[3:], right_target_xyz, right_target_quat)
    
    # left_hand_poses = positions[frame_idx].copy()
    left_hand_poses = np.array([0, -0.381, 0.45667, 0.707, 0.707, 0.0, 0])
    left_target_xyz = np.array(left_hand_poses[:3], dtype=float)
    left_target_quat = np.array(left_hand_poses[3:], dtype=float)
    # left_target_xyz, left_target_quat = compute_relative_pose(spine2[:3], spine2[3:], left_target_xyz, left_target_quat)
    
    # target_quat = np.array([0.723, 0.245, -0.604, 0.215], dtype=float)

    current_state = env.data.qpos.copy()
    
    current_right_hand_poses = current_state[15:21]
    right_target_matrix = kinematics.quaternion_to_matrix(right_target_xyz, right_target_quat)
    right_ik_solutions = kinematics.inverse_kinematics(right_target_matrix, filter_limits=True, filter_ls=True)
    # 如果有结果
    print(right_ik_solutions)
    if right_ik_solutions != []:
        ik_array = np.array(right_ik_solutions)
        diffs = np.linalg.norm(ik_array - current_right_hand_poses, axis=1)
        closest_idx = np.argmin(diffs)
        right_ik_solutions = right_ik_solutions[closest_idx]
    else:
        right_ik_solutions = current_right_hand_poses.copy()

    current_left_hand_poses = current_state[9:15]
    left_target_matrix = kinematics.quaternion_to_matrix(left_target_xyz, left_target_quat)
    left_ik_solutions = kinematics.inverse_kinematics(left_target_matrix, filter_limits=True, filter_ls=True)
    if left_ik_solutions is not None:
        ik_array = np.array(left_ik_solutions)
        diffs = np.linalg.norm(ik_array - current_left_hand_poses, axis=1)
        closest_idx = np.argmin(diffs)
        left_ik_solutions = left_ik_solutions[closest_idx]
    else:
        left_ik_solutions = current_left_hand_poses.copy()
    
    # 躯干底盘控制
    
    # 腰部控制
    rpy_spine2 = R.from_quat([spine2[3], spine2[4], spine2[5], spine2[6]]).as_euler('xyz', degrees=True)
    waist_ang = rpy_spine2[0]
    waist_rad = np.radians(waist_ang)

    floor = np.min([left_foot[1], right_foot[1]])
    waist_height = spine2[1] - floor

    # 头部控制
    rpy_spine3 = R.from_quat([spine3[3], spine3[4], spine3[5], spine3[6]]).as_euler('xyz', degrees=True)
    rpy_head = R.from_quat([head[3], head[4], head[5], head[6]]).as_euler('xyz', degrees=True)
    head_rx = waist_ang - rpy_head[0]

    # 4. 发送给机器人，数据整理
    action = np.zeros(22)
    action[10:16] = 0.2
    action[16:22] = right_ik_solutions
    action[6] = waist_height - 0.6
    action[7] = - waist_rad

    action[8] = (rpy_head[1]-rpy_spine3[1])/180*np.pi
    action[9] = head_rx/180*np.pi

    action[0] = spine2[2]
    action[1] = spine2[0]
    action[3]=rpy_spine2[1]/180*np.pi
    
    env.step(action)

    # frame_idx = (frame_idx + 1) % num_frames

glfw.terminate()
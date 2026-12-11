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
from utils.read_motion import read_motion

import xrobotoolkit_sdk as xrt

xrt.init()

positions = read_motion("assets/body_tracking_data.csv")
num_frames = positions.shape[0]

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

urdf_path = r"assets/arm_urdf/arm.urdf"
    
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

    # 当前目标笛卡尔位置
    # target_xyz = positions[frame_idx].copy()
    # poses = xrt.get_body_joints_pose()
    # spine2 = poses[6]
    
    right_hand_poses = positions[frame_idx].copy()
    right_hand_poses = np.array([right_hand_poses[2], -0.38, 0.45 + right_hand_poses[1], 0.707, 0.707, 0.0, 0])
    print(f"right_hand_poses = {right_hand_poses}")
    # right_hand_poses = np.array([0, -0.281, 0.45667, 0.707, 0.707, 0.0, 0])
    # right_hand_poses[2], right_hand_poses[0] = right_hand_poses[0], -right_hand_poses[2]
    right_target_xyz = np.array(right_hand_poses[:3], dtype=float)
    right_target_quat = np.array(right_hand_poses[3:], dtype=float)
    # right_target_xyz, right_target_quat = compute_relative_pose(spine2[:3], spine2[3:], right_target_xyz, right_target_quat)
    
    left_hand_poses = positions[frame_idx].copy()
    left_hand_poses = np.array([0, -0.381, 0.45667, 0.707, 0.707, 0.0, 0])
    left_target_xyz = np.array(left_hand_poses[:3], dtype=float)
    left_target_quat = np.array(left_hand_poses[3:], dtype=float)
    # left_target_xyz, left_target_quat = compute_relative_pose(spine2[:3], spine2[3:], left_target_xyz, left_target_quat)
    
    # target_quat = np.array([0.723, 0.245, -0.604, 0.215], dtype=float)

    current_state = env.data.qpos.copy()
    current_right_hand_poses = current_state[15:21]
    right_target_matrix = kinematics.quaternion_to_matrix(right_target_xyz, right_target_quat)
    right_ik_solutions = kinematics.inverse_kinematics(right_target_matrix, filter_limits=True, filter_ls=True)
    ik_array = np.array(right_ik_solutions)
    diffs = np.linalg.norm(ik_array - current_right_hand_poses, axis=1)
    closest_idx = np.argmin(diffs)
    right_ik_solutions = right_ik_solutions[closest_idx]

    current_left_hand_poses = current_state[9:15]
    left_target_matrix = kinematics.quaternion_to_matrix(left_target_xyz, left_target_quat)
    left_ik_solutions = kinematics.inverse_kinematics(left_target_matrix, filter_limits=True, filter_ls=True)
    ik_array = np.array(left_ik_solutions)
    diffs = np.linalg.norm(ik_array - current_left_hand_poses, axis=1)
    closest_idx = np.argmin(diffs)
    left_ik_solutions = left_ik_solutions[closest_idx]
    # 4. 发送给机器人
    action = np.zeros(21)
    action[9:15] = left_ik_solutions
    action[15:21] = right_ik_solutions
    env.step(action)

    frame_idx = (frame_idx + 1) % num_frames

glfw.terminate()
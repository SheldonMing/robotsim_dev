import mujoco
import glfw
import numpy as np
import csv

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.eaik_sdk import EAKinematics

# -------------------------
# 启动你的 SimEnv
# -------------------------
from robot.base import SimEnv

import xrobotoolkit_sdk as xrt

xrt.init()
# -------------------------
# 读取 CSV 并提取 Right_Hand 与 Spine2
# -------------------------
csv_file = "assets/body_tracking_data.csv"
joint_names = ["Spine2", "Right_Hand"]  # 只取两个关节
positions = []

with open(csv_file, newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        spine2 = np.array([
            float(row["Spine2_px"]),
            float(row["Spine2_py"]),
            float(row["Spine2_pz"])
        ])
        right_hand = np.array([
            float(row["Right_Hand_px"]),
            float(row["Right_Hand_py"]),
            float(row["Right_Hand_pz"])
        ])
        # 存储相对位置 (Right_Hand - Spine2)
        positions.append(right_hand - spine2)

positions = np.array(positions)  # shape: (frames, 3)
num_frames = positions.shape[0]

xml_path = "assets/arm_urdf/1urdf1.0.SLDASM.xml"  # ← 你的 MJCF 模型
env = SimEnv(xml_path, camera_names=("ground_cam", ))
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

urdf_path = r"assets/arm_urdf/1urdf1.0.SLDASM.urdf"
    
# 初始化运动学求解器
kinematics = EAKinematics(urdf_path)

# ============================================================
# 主循环：渲染 + 控制
# ============================================================

frame_idx = 0
while not glfw.window_should_close(window):
    if frame_idx % 10 != 0:
        frame_idx += 1
        continue

    # 当前目标笛卡尔位置
    # target_xyz = positions[frame_idx].copy()
    right_hand_poses = xrt.get_body_joints_pose()
    target_xyz = np.array(right_hand_poses[-1][:3], dtype=float)
    target_xyz[2] = -target_xyz[2]
    
    target_quat = np.array(right_hand_poses[-1][3:], dtype=float)

    # 1. 笛卡尔位姿 -> 齐次变换矩阵
    target_matrix = kinematics.quaternion_to_matrix(target_xyz, target_quat)
    
    # 2. 求逆运动学所有解
    ik_solutions = kinematics.inverse_kinematics(target_matrix, filter_limits=False, filter_ls=False)

    # 获取当前机器人状态
    current_state = env.data.qpos.copy()  # 或者根据你的模型选择 qvel

    # 3. 选取与当前状态最接近的 IK 解
    ik_array = np.array(ik_solutions)
    diffs = np.linalg.norm(ik_array - current_state, axis=1)
    closest_idx = np.argmin(diffs)
    closest_ik = ik_solutions[closest_idx]

    # 4. 发送给机器人
    env.step(closest_ik)

    frame_idx = (frame_idx + 1) % num_frames

glfw.terminate()
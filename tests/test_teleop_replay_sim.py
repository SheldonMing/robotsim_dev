import csv
import mujoco
import mujoco.viewer
import numpy as np
import time
import zmq
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IK.mink_IK import *

xml_path = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/nscene.xml"  # 替换为实际路径
urdf_path = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/arm.urdf"  # 替换为实际路径
kinematics = MinkIKKinematics(
    urdf_path=urdf_path,
    xml_path=xml_path,
    base_link="base_link",
    ee_link="link6",
    ee_site="attachment_site",
    position_cost = 0.4,
    orientation_cost = 0.1,
    lm_damping = 1,
)

filename = "target_poses2.csv"
data_list = []

with open(filename, newline='') as f:
    reader = csv.reader(f)
    header = next(reader)  # 如果有表头
    for row in reader:
        # row 是列表，每一项都是字符串
        # 如果需要转 float：
        row = [float(x) for x in row]
        data_list.append(row)

model = mujoco.MjModel.from_xml_path(
    "/home/nvidia/Documents/ZED/sim/assets/arm_inverse_1211/arm.xml"
)
data = mujoco.MjData(model)
pre_action = None

with mujoco.viewer.launch_passive(model, data) as viewer:
    for action in data_list:
        target_pos = np.array(action[0:3])
        target_quat = np.array(action[3:7])  # qw, qx, qy, qz

        ik_results = kinematics.inverse_kinematics_from_xyz_wxyz(
            target_pos,
            target_quat,
            filter_limits=False,
            filter_ls=False,
            debug=False,
            init_joints=pre_action,  # 使用默认初始值，与 arm_panda.py 的初始化逻辑对应
            # init_joints=np.zeros(6),
            dt=0.02,
        )

        if ik_results is not None:
            first_iks = ik_results
            print("找到 IK 结果，共 {} 组解，第一组关节角度：{}".format(len(first_iks), first_iks[0]))
        else:
            print("未找到 IK 结果")

        data.qpos = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0] + first_iks[0])
        pre_action = data.qpos.copy()
        data.qvel = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(0.1)

import zmq
import json
import mujoco
import numpy as np
import sys
import os
import mujoco.viewer
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IK.mink_IK import *

context = zmq.Context()
sub_socket = context.socket(zmq.SUB)
# sub_socket.connect("tcp://192.168.200.10:8848")  # 改成你的发送端 IP
sub_socket.connect("tcp://127.0.0.1:8848")  # 改成你的发送端 IP
sub_socket.setsockopt(zmq.SUBSCRIBE, b"control") # 订阅 control topic

XML_PATH = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/nscene.xml"
URDF_PATH = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/arm.urdf"
SIM_XML_PATH = "/home/nvidia/Documents/ZED/sim/assets/arm_inverse_1211/arm.xml"

model = mujoco.MjModel.from_xml_path(SIM_XML_PATH)
data = mujoco.MjData(model)

model = mujoco.MjModel.from_xml_path(SIM_XML_PATH)
data = mujoco.MjData(model)
data.qpos[0:6] = np.zeros(6)
data.qvel[0:6] = np.zeros(6)
mujoco.mj_step(model, data)

IK_POSITION_COST = 0.5
IK_ORIENTATION_COST = 0.1
IK_LM_DAMPING = 0.5
kinematics = MinkIKKinematics(
        urdf_path=URDF_PATH,
        xml_path=XML_PATH,
        base_link="base_link",
        ee_link="link6",
        ee_site="attachment_site",
        position_cost=IK_POSITION_COST,
        orientation_cost=IK_ORIENTATION_COST,
        lm_damping=IK_LM_DAMPING,
    )

with mujoco.viewer.launch_passive(model, data) as viewer:
    while True:
        try:
            topic, msg = sub_socket.recv_multipart()
            message = json.loads(msg.decode())
            print("收到消息:", message)
            if message['command'] == "start":
                continue
            if message['command'] == "back_zero":
                continue
            new_pos = np.array(message['pose_xyz'])
            target_quat = np.array(message['pose_quat'])
            first_iks = kinematics.inverse_kinematics_from_xyz_wxyz(
                new_pos,
                target_quat,
                filter_limits=False,
                filter_ls=False,
                debug=False,
                init_joints=np.zeros(6),  # 使用默认初始值，与 arm_panda.py 的初始化逻辑对应
                dt=0.02,
            )
            data.qpos = np.array(first_iks[0])
            data.qvel = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            mujoco.mj_step(model, data)
            viewer.sync()
        except KeyboardInterrupt:
            break

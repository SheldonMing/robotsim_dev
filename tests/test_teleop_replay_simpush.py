import csv
import mujoco
import mujoco.viewer
import numpy as np
import time
import zmq
import os
import sys
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IK.mink_IK import *

context = zmq.Context()
req_socket = context.socket(zmq.REQ)

# 绑定本机端口（所有局域网设备都能连）
req_socket.connect("tcp://192.168.5.55:5558")
req_socket.setsockopt(zmq.RCVTIMEO, 5000)  # 5秒超时

xml_path = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/nscene.xml"  # 替换为实际路径
urdf_path = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/arm.urdf"  # 替换为实际路径
kinematics = MinkIKKinematics(
    urdf_path=urdf_path,
    xml_path=xml_path,
    base_link="base_link",
    ee_link="link6",
    ee_site="attachment_site",
)

filename = "target_poses.csv"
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

try:
    # 发送开始标识
    start_message = {"command": "start"}
    req_socket.send(json.dumps(start_message).encode('utf-8'))
    try:
        response = req_socket.recv()
        result = json.loads(response.decode('utf-8'))
        if result.get('status') == 'ok':
            logger.info("✓ 服务端已确认开始，开始发送遥操作点位...")
        else:
            logger.warning(f"开始命令确认失败: {result.get('message', 'unknown error')}")
    except zmq.Again:
        logger.error(f"接收开始响应超时")
    except json.JSONDecodeError as e:
        logger.error(f"开始响应解析错误: {e}")
except Exception as e:
    logger.error(f"发送开始命令失败: {e}")

with mujoco.viewer.launch_passive(model, data) as viewer:
    for action in data_list:
        new_pos = np.array(action[0:3])
        target_quat = np.array(action[3:7])  # qw, qx

        first_iks = kinematics.inverse_kinematics_from_xyz_wxyz(
                new_pos,
                target_quat,
                filter_limits=False,
                filter_ls=False,
                debug=False,
                init_joints=np.zeros(6),  # 使用默认初始值，与 arm_panda.py 的初始化逻辑对应
                dt=0.02,
            )
        
        data.qpos = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0] + first_iks[0])
        data.qvel = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        mujoco.mj_step(model, data)
        viewer.sync()

        message = {
                'command': 'pose',
                'pose_xyz': new_pos.tolist() if isinstance(new_pos, np.ndarray) else list(new_pos),
                'pose_quat': target_quat.tolist() if isinstance(target_quat, np.ndarray) else list(target_quat),
                'timestamp': time.time(),
            }
        req_socket.send(json.dumps(message).encode('utf-8'))
        print("Target iks:", message)
        reply = json.loads(req_socket.recv().decode('utf-8'))
        print("收到回复:", reply)
        time.sleep(0.1)
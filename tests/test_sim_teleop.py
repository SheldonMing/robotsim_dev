import mujoco
import mujoco.viewer
import numpy as np
import time
import zmq
import sys
import os
import csv
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IK.mink_IK import *

model = mujoco.MjModel.from_xml_path(
    "/home/nvidia/Documents/ZED/sim/assets/arm_inverse_1211/arm.xml"
)
data = mujoco.MjData(model)

context = zmq.Context()
socket = context.socket(zmq.SUB)
socket.connect("tcp://localhost:6789")
socket.setsockopt_string(zmq.SUBSCRIBE, "")

req_socket = context.socket(zmq.REQ)

# 绑定本机端口（所有局域网设备都能连）
req_socket.connect("tcp://192.168.5.55:5558")
req_socket.setsockopt(zmq.RCVTIMEO, 5000)  # 5秒超时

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

xml_path = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/nscene.xml"  # 替换为实际路径
urdf_path = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/arm.urdf"  # 替换为实际路径
kinematics = MinkIKKinematics(
    urdf_path=urdf_path,
    xml_path=xml_path,
    base_link="base_link",
    ee_link="link6",
    ee_site="attachment_site",
)
test_joints = np.zeros(6)
fk_matrix = kinematics.forward_kinematics(test_joints)
actual_pos = fk_matrix[:3, 3]
actual_rot = fk_matrix[:3, :3]
print(actual_pos, actual_rot)
safe_point = fk_matrix
gripper_command = 0.0  # 张开

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # xunhuan gripper 0.0 -> 1.0 -> 0.0
        t = time.time()
        msg = socket.recv_pyobj()
        right_pose_rel = msg[:7]
        left_pose_rel = msg[7:14]
        
        T_safe = safe_point.copy()  # 4x4
        pos_safe = T_safe[:3, 3]
        rot_safe = T_safe[:3, :3]

        # 提取相对平移和旋转
        pos_rel = np.array(right_pose_rel[0:3])  # 假设是 [x, y, z]
        quat_rel = np.array(right_pose_rel[3:7])  # 假设是 [x, y, z, w]

        right_gripper = msg[16]
        gripper_command = right_gripper  # 直接使用右手抓取指令

        # 坐标系旋转矩阵
        R_change = np.array([
            [0, 0, 1],
            [1, 0, 0],
            [0, 1, 0]
        ])

        R_change2 = np.array([
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ])

        # 转换平移
        pos_rel = R_change @ pos_rel

        # 转换旋转
        rot_rel_src = R.from_quat([quat_rel[0], quat_rel[1], quat_rel[2], quat_rel[3]]).as_matrix()
        rot_rel_tgt = R_change @ rot_rel_src @ R_change.T  # 坐标系变换
        rot_rel_tgt = R_change2 @ rot_rel_tgt @ R_change2.T
        quat_rel = R.from_matrix(rot_rel_tgt).as_quat()  # 返回 [x,y,z,w]

        # 旋转矩阵
        from scipy.spatial.transform import Rotation as R
        rot_rel = R.from_quat([quat_rel[0], quat_rel[1], quat_rel[2], quat_rel[3]]).as_matrix()  # 转 [x,y,z,w] -> rot

        # 累加旋转和平移
        new_rot = rot_safe @ rot_rel_tgt
        new_pos = pos_safe + pos_rel

        # 构造新的末端位姿 4x4
        T_target = np.eye(4)
        T_target[:3, :3] = new_rot
        T_target[:3, 3] = new_pos
        target_quat = R.from_matrix(new_rot).as_quat()  # [x,y,z,w]
        target_quat = np.array([target_quat[3], target_quat[0], target_quat[1], target_quat[2]])  # 转为 [w,x,y,z]
        print("Target pos:", new_pos)
        print("Target quat:", target_quat)

        # 逆解计算关节角
        first_iks = kinematics.inverse_kinematics_from_xyz_wxyz(
            new_pos,
            target_quat,
            filter_limits=False,
            filter_ls=False,
            debug=False,
            init_joints=np.zeros(6),  # 使用默认初始值，与 arm_panda.py 的初始化逻辑对应
            dt=0.02,
        )

        # save csv
        
        with open('target_poses2.csv', 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            # writer.writerow(['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz'])  # 表头
            writer.writerow([new_pos[0], new_pos[1], new_pos[2],
                             target_quat[0], target_quat[1], target_quat[2], target_quat[3]])
            
        # message = {
        #         'command': 'pose',
        #         'pose_xyz': new_pos.tolist() if isinstance(new_pos, np.ndarray) else list(new_pos),
        #         'pose_quat': target_quat.tolist() if isinstance(target_quat, np.ndarray) else list(target_quat),
        #         'gripper': gripper_command,
        #         'timestamp': time.time(),
        #     }
        # req_socket.send(json.dumps(message).encode('utf-8'))
        # print("Target iks:", message)
        # reply = json.loads(req_socket.recv().decode('utf-8'))
        # print("收到回复:", reply)
        
        data.qpos = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0] + first_iks[0])
        data.qvel = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(0.01)

import zmq
import numpy as np
import xrobotoolkit_sdk as xrt
from scipy.spatial.transform import Rotation as R
import json
import time

context = zmq.Context()
socket_xr = context.socket(zmq.PUB)
socket_xr.bind("tcp://*:4399")  # 监听5300端口

xrt.init()

while True:
    try:
        start = time.time()
        poses = xrt.get_body_joints_pose()
        # print(poses)
        spine2 = np.array(poses[6])
        base_X = spine2[2]
        base_Y = spine2[0]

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
        print(xrt.get_right_menu_button(), xrt.get_left_menu_button())
        if xrt.get_A_button():
            msg = {
                "command": "start",
                "base_X": base_X,
                "base_Y": base_Y,
                "pitch": pitch,
            }
            socket_xr.send_multipart([b"control", json.dumps(msg).encode("utf-8")])
            print("start")
            
        elif xrt.get_Y_button():
            msg = {
                "command": "end",
                "base_X": base_X,
                "base_Y": base_Y,
                "pitch": pitch,
            }
            socket_xr.send_multipart([b"control", json.dumps(msg).encode("utf-8")])
            print("end")
            
        elif xrt.get_B_button():
            msg = {
                "command": "reset",
                "base_X": base_X,
                "base_Y": base_Y,
                "pitch": pitch,
            }
            socket_xr.send_multipart([b"control", json.dumps(msg).encode("utf-8")])
            while xrt.get_B_button():
                time.sleep(0.1)
            time.sleep(1)
            print("reset")
            continue
        
        else:
            msg = {
            "command": "base",
            "base_X": base_X,
            "base_Y": base_Y,
            "pitch": pitch,
        }
            socket_xr.send_multipart([b"control", json.dumps(msg).encode("utf-8")])
        end = time.time()
        print(f"Time taken: {end - start} seconds")
        print(f"[TX] {msg['command']} base_X={base_X} base_Y={base_Y} pitch={pitch}")

        if end - start < 0.1:
            time.sleep(0.1 - (end - start))
        else:
            print("Time taken is too long")
    except Exception as e:
        print(e)
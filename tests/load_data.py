import os
import csv
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# ----------------- 1. 加载 dataset -----------------
dataset_path = '/home/nvidia/Documents/ZED/sim/real_data/data_20260113_184014_re'
dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260121_181052'
dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260126_180321_2'
dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260126_203948_mix'
dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/merged_huanshou_base'
dataset_path = '/opt/project/robosim/real_data/test_data_20260404_183113'
# dataset_path = '/home/nvidia/Documents/ZED/sim/real_data/test_data_20260304_135532'
print("Loading dataset from:", dataset_path)

dataset = LeRobotDataset(repo_id='replay', root=dataset_path, video_backend='pyav')
print("Dataset loaded successfully. Number of frames:", len(dataset))
dataset_2 = LeRobotDataset(repo_id='replay', root=dataset_path, video_backend='pyav', episodes=[0])
import time
for i in range(len(dataset)):
    start = time.time()
    frame = dataset[i]
    end = time.time()
    print(f"Time taken: {end - start} seconds")

# ----------------- 2. 准备输出 CSV 文件 -----------------
output_csv = os.path.join(dataset_path, "control_data.csv")
fieldnames = [
    "base_x", "base_y", "base_z", "base_pitch",
    "waist_height", "waist_roll",
    "head_rx", "head_rz", 
    # right_hand_pose
    "r_x", "r_y", "r_z", "r_qw", "r_qx", "r_qy", "r_qz", "r_finger",
    # left_hand_pose
    "l_x", "l_y", "l_z", "l_qw", "l_qx", "l_qy", "l_qz", "l_finger",
]

# ----------------- 3. 遍历 dataset，写入 CSV -----------------
with open(output_csv, mode="w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for idx in range(len(dataset)):
        frame = dataset[idx]

        # frame 里的控制数据
        control = frame["control"]
        if hasattr(control, "detach"):   # torch tensor
            control = control.detach().cpu().numpy()

        # 如果 control 是 dict（按你之前 add_frame 存的）
        if isinstance(control, dict):
            # 拆开
            base = control["base_xyz_pitch"]
            waist = control["waist_height_roll"]
            head = control["head_action"]
            r_hand = control["right_hand_poses"]
            l_hand = control["left_hand_poses"]
        else:
            # 否则按顺序取 (22,)
            r_hand = control[8:15]
            r_finger = control[15]
            l_hand = control[16:23]
            l_finger = control[23]
            head_rx = control[6]
            head_rz = control[7]

        # 构建行
        row = {
            "head_rx": head_rx, "head_rz": head_rz,
            "r_x": r_hand[0], "r_y": r_hand[1], "r_z": r_hand[2], "r_qw": r_hand[3], "r_qx": r_hand[4], "r_qy": r_hand[5], "r_qz": r_hand[6], "r_finger": r_finger,
            "l_x": l_hand[0], "l_y": l_hand[1], "l_z": l_hand[2], "l_qw": l_hand[3], "l_qx": l_hand[4], "l_qy": l_hand[5], "l_qz": l_hand[6], "l_finger": l_finger,
        }

        writer.writerow(row)

print("Control data exported to CSV:", output_csv)

import csv
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


import csv
import numpy as np


def read_motion(csv_file):
    rows = []

    # 固定四元数（可自行修改）
    fixed_quat = np.array([0.707, 0.0, 0.707, 0.0], dtype=float)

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

            # 相对位置
            rel_pos = right_hand - spine2  # (3,)

            # 拼接固定四元数 → (3+4=7)
            full_row = np.concatenate([rel_pos, fixed_quat])  # (7,)

            rows.append(full_row)

    return np.array(rows)   # shape: (N,7)

if __name__ == "__main__":
    csv_file = r"/home/dev/project/sim/assets/body_tracking_data.csv"
    positions = read_motion(csv_file)
    num_frames = positions.shape[0]
    print(positions.shape)
    print(positions)
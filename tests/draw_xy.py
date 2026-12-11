import os
import numpy as np
import matplotlib.pyplot as plt
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# ----------------- 1. 加载 dataset -----------------
dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260126_171044_dimian'
print("Loading dataset from:", dataset_path)

dataset = LeRobotDataset(
    repo_id='replay',
    root=dataset_path,
    video_backend='pyav'
)
print("Dataset loaded successfully. Number of frames:", len(dataset))

# ----------------- 2. 收集 base_xy + rz -----------------
base_x = []
base_y = []
base_rz = []

num_frames = min(3000, len(dataset))

for i in range(num_frames):
    frame = dataset[i]
    control = frame["control"]

    base_x.append(control[0])
    base_y.append(control[1])
    base_rz.append(control[3])   # rz (yaw)

base_x = np.array(base_x)
base_y = np.array(base_y)
base_rz = np.array(base_rz)

# ----------------- 3. 绘制轨迹 -----------------
plt.figure(figsize=(6, 6))

plt.plot(base_x, base_y, linewidth=2, label="trajectory")
plt.scatter(base_x[0], base_y[0], c="green", s=60, label="start")
plt.scatter(base_x[-1], base_y[-1], c="red", s=60, label="end")

# ----------------- 4. 绘制朝向（rz） -----------------
step = 1          # 每 50 帧画一个箭头
arrow_len = 0.1    # 箭头长度（按你坐标尺度调）

dx = np.cos(-base_rz)
dy = np.sin(-base_rz)

plt.quiver(
    base_x[::step],
    base_y[::step],
    dx[::step],
    dy[::step],
    angles='xy',
    scale_units='xy',
    scale=1 / arrow_len,
    color='blue',
    width=0.003,
    alpha=0.8,
    label="orientation (rz)"
)

plt.xlabel("Base X")
plt.ylabel("Base Y")
plt.title("Robot Base XY Trajectory with Orientation")
plt.axis("equal")
plt.grid(True)
plt.legend()

# ----------------- 5. 保存结果 -----------------
output_path = os.path.join(dataset_path, "base_xy_trajectory_with_rz.png")
plt.savefig(output_path, dpi=150, bbox_inches="tight")
plt.close()

print("Trajectory image saved to:", output_path)

import csv

# ----------------- 6. 保存 xy + rz 为 CSV -----------------
csv_path = os.path.join(dataset_path, "base_xy_rz.csv")

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["base_x", "base_y", "base_rz"])  # 表头

    for x, y, rz in zip(base_x, base_y, base_rz):
        writer.writerow([x, y, rz])

print("XY + RZ saved to:", csv_path)

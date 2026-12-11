import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# ----------------- 1. 加载 dataset -----------------
dataset_path = '/home/nvidia/Documents/ZED/sim/real_data/data_20260113_184014_re'
dataset = LeRobotDataset(repo_id='replay', root=dataset_path, video_backend='pyav')

print("Dataset length:", len(dataset))

# ----------------- 2. 收集轨迹 -----------------
obs_xyz_list = []
r_xyz_list = []
l_xyz_list = []

for idx in range(300):
    frame = dataset[idx]

    # -------- observation.state --------
    state = np.asarray(frame["observation.state"])
    if state.shape[0] >= 3:
        obs_xyz_list.append(state[0:3])

    # -------- control --------
    control = frame["control"]

    # if isinstance(control, dict):
    #     r_hand = np.asarray(control["right_hand_poses"])
    #     l_hand = np.asarray(control["left_hand_poses"])
    # else:
    #     r_hand = np.asarray(control[0:7])
    #     l_hand = np.asarray(control[8:15])

    r_xyz_list.append(control[0:3])
    l_xyz_list.append(control[0:3])

# 转成 numpy
obs_xyz = np.array(obs_xyz_list)*1000
r_xyz = np.array(r_xyz_list)*1000
l_xyz = np.array(l_xyz_list)*1000

print("obs_xyz:", obs_xyz.shape)
print("r_xyz:", r_xyz.shape)
print("l_xyz:", l_xyz.shape)

# ----------------- 3. 3D 可视化（上色 + 美观） -----------------
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection="3d")

# === observation.state：灰色实线（结构参考）===
if len(obs_xyz) > 0:
    ax.plot(
        obs_xyz[:, 0],
        obs_xyz[:, 1],
        obs_xyz[:, 2],
        color="gray",
        linewidth=30,
        alpha=0.8,
        label="observation.state"
    )

# === right hand：按时间上色（重点）===
t = np.arange(len(r_xyz))
sc_r = ax.scatter(
    r_xyz[:, 0],
    r_xyz[:, 1],
    r_xyz[:, 2],
    c=t,
    cmap="viridis",
    s=18,
    label="right hand"
)

# === left hand：固定蓝色虚线（对比）===
ax.plot(
    l_xyz[:, 0],
    l_xyz[:, 1],
    l_xyz[:, 2],
    color="tab:blue",
    linestyle="--",
    linewidth=30,
    alpha=0.9,
    label="left hand"
)

# === 起点 / 终点标记（非常有用）===
ax.scatter(*r_xyz[0], color="green", s=80, label="start")
ax.scatter(*r_xyz[-1], color="red", s=80, label="end")

# === 坐标轴 & 视觉 ===
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("3D Trajectory Visualization", pad=12)

# 坐标等比例（非常重要）
ax.set_box_aspect([1, 1, 1])

# 颜色条（时间）
cbar = plt.colorbar(sc_r, ax=ax, pad=0.08)
cbar.set_label("time step")

ax.legend()
plt.tight_layout()
plt.show()


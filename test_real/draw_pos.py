import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# ----------------- 加载 dataset -----------------
dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260121_140146'
dataset = LeRobotDataset(
    repo_id='replay',
    root=dataset_path,
    video_backend='pyav'
)

# ----------------- 收集 state / control -----------------
states = []
controls = []

for i in range(len(dataset)):
    frame = dataset[i]
    states.append(frame['observation.state'])  # [x,y,z,qx,qy,qz,qw]
    controls.append(frame['control'])

states = np.asarray(states)
controls = np.asarray(controls)

pos = states[:, 10:13]
quat = states[:, 13:17]   # xyzw

# ----------------- quat -> rpy -----------------
rpy = R.from_quat(quat).as_euler('xyz', degrees=True)  # (T,3)

t = np.arange(len(states))

# ----------------- 画图 -----------------
plt.figure(figsize=(12, 10))

# ---- Position ----
plt.subplot(3, 1, 1)
plt.plot(t, pos[:, 0], label='x')
plt.plot(t, pos[:, 1], label='y')
plt.plot(t, pos[:, 2], label='z')
plt.title("Position")
plt.ylabel("meters")
plt.legend()

# ---- Orientation (RPY) ----
plt.subplot(3, 1, 2)
plt.plot(t, rpy[:, 0], label='roll')
plt.plot(t, rpy[:, 1], label='pitch')
plt.plot(t, rpy[:, 2], label='yaw')
plt.title("Orientation (RPY)")
plt.ylabel("degrees")
plt.legend()

# ---- Control ----
plt.subplot(3, 1, 3)
for i in range(controls.shape[1]):
    plt.plot(t, controls[:, i], label=f'control[{i}]')
plt.title("Control")
plt.xlabel("Time step")
plt.ylabel("Value")
plt.legend(ncol=4, fontsize=8)

plt.tight_layout()
plt.show()

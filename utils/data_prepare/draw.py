import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import art3d
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from matplotlib import cm
import cv2
from tqdm import tqdm

# ================== 加载 dataset ==================
dataset_path = r'C:\Users\26551\Desktop\cs\work\show\data_20260204_135121_control' # 放慢5倍，加入噪声 
dataset_path = r'C:\Users\26551\Desktop\cs\work\show\data_20260204_134722_state'
dataset_path = r'C:\Users\26551\Desktop\cs\work\show\test_data_20260304_154221'
dataset_path = r'/opt/project/robosim/real_data/test_data_20260403_123951'
dataset_path = r'/opt/project/robosim/real_robot_data/data_20260402_222653'
dataset_path = '/opt/project/robosim/real_robot_data/replay_data_20260403_170907'
dataset_path = '/opt/project/robosim/real_robot_data/replay_data_20260403_171512'
dataset_path = '/opt/project/robosim/real_robot_data/replay_data_20260403_171838'
dataset_path = '/opt/project/robosim/real_data/test_data_20260406_234906'
dataset_path = '/opt/project/robosim/real_robot_paomo_data/merged/merged_0404_0406_191'
dataset_path = '/opt/project/robosim/real_data/test_data_20260409_184150'
# dataset_path = r'C:\Users\26551\Desktop\cs\work\show\test_data_20260304_232241'
# dataset_path = r'C:\Users\26551\Desktop\cs\work\show\test_data_20260309_103228'
# dataset_path = r'C:\Users\26551\Desktop\cs\work\show\test_data_20260309_144125'
# dataset_path = r'C:\Users\26551\Desktop\cs\work\show\data_20260204_185442's

# len(LeRobotDataset) 是总帧数，不是 episode 数；episodes=[j] 里的 j 必须是 episode_index。
# 用 meta/info.json 的 total_episodes 遍历，否则会按帧号去筛 episode，第二帧起就无数据。
_root = Path(dataset_path)
with open(_root / "meta" / "info.json", encoding="utf-8") as _f:
    _n_episodes = int(json.load(_f)["total_episodes"])

_out_dir = Path(__file__).resolve().parent / "image"
_out_dir.mkdir(parents=True, exist_ok=True)

# plot all episode
episode_idxs = [j for j in range(_n_episodes)]

episode_idxs = [0]

for j in episode_idxs:
    dataset = LeRobotDataset(
        repo_id='replay',
        root=dataset_path,
        video_backend="torchcodec",
        episodes=[j]
    )

    # ================== 收集 state / control ==================
    controls = []
    states = []
    control_origins = []
    tasks = []
    for i in tqdm(range(len(dataset))):
        frame = dataset[i]
        state = frame['observation.state']
        control = frame['control']
        control_origin = frame['control_origin']
        task = frame['task']  # 新增：0~35 的数字

        controls.append(control)
        states.append(state)
        control_origins.append(control_origin)
        tasks.append(task)  # 新增

    # 转成 numpy，方便切片
    states = np.array(states)   # shape: [T, D]
    # 向后移动16步
    # temp = states[0:16]
    # states = states[16:]
    # states = np.concatenate([states, temp])

    controls = np.array(controls)   # shape: [T, D]
    control_origins = np.array(control_origins)
    # 向后移动16步
    temp = control_origins[0:16]
    control_origins = control_origins[16:]
    control_origins = np.concatenate([control_origins, temp])
    tasks = np.array(tasks)  # 新增

    # 时间轴
    t = np.arange(len(states))

    # 取前三个维度
    x = states[:, 8]
    y = states[:, 9]
    z = states[:, 10]
    control_x = controls[:, 8]
    control_y = controls[:, 9]
    control_z = controls[:, 10]
    control_origin_x = control_origins[:, 8]
    control_origin_y = control_origins[:, 9]
    control_origin_z = control_origins[:, 10]
    gripper = controls[:, 17]  # 17 位是夹爪
    gripper_state = states[:, 17]

    plt.figure(figsize=(10, 4))

    # 找到 task 比前一帧小的那些帧（从第 1 帧开始比较）
    drop_mask = tasks[1:] < tasks[:-1]
    drop_t = t[1:][drop_mask]

    # 在这些时间点画竖线
    for tt in drop_t:
        plt.axvline(x=tt, color='k', linestyle='--', alpha=0.3)

    # 原来的连续曲线（不带颜色）
    plt.plot(t, x, label='x')
    plt.plot(t, y, label='y')
    plt.plot(t, z, label='z')
    plt.plot(t, control_x, label='control x', color='C3')
    plt.plot(t, control_y, label='control y', color='C4')
    plt.plot(t, control_z, label='control z', color='C5')
    plt.plot(t, gripper, label='gripper', color='k')  # 夹爪数值曲线

    # 如果也想像前面一样画点（每帧或每 16 帧）
    idx = np.arange(0, len(t), 1)  # 每 16 帧一个点；如果你已经有 idx 就复用
    plt.scatter(t[idx], gripper[idx], color='k', s=20)
    plt.scatter(t[idx], gripper_state[idx], color='r', s=20)

    # 每 16 帧一个索引
    idx = np.arange(0, len(t), 1)
    plt.xlabel('Time step')
    plt.ylabel('Position')
    plt.title('State XYZ and Control XYZ over Time')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    # plt.show()

    # 保存图片（手部等末端 xyz + 夹爪）
    plt.savefig(_out_dir / f'control_state_{j}.png')
    plt.close()

    # --- Base：前 4 维 base_x, base_y, base_z, base_pitch ---
    base_names = ('base_x', 'base_y', 'base_z', 'base_pitch')
    colors = ('C0', 'C1', 'C2', 'C3')
    plt.figure(figsize=(10, 6))
    for tt in drop_t:
        plt.axvline(x=tt, color='k', linestyle='--', alpha=0.3)
    for bi, name in enumerate(base_names):
        c = colors[bi]
        plt.plot(t, states[:, bi], label=f'state {name}', color=c)
        plt.plot(t, controls[:, bi], label=f'control {name}', color=c, linestyle='--', alpha=0.9)
        plt.plot(t, control_origins[:, bi], label=f'control_origin {name}', color=c, linestyle=':', alpha=0.75)
    plt.xlabel('Time step')
    plt.ylabel('Value')
    plt.title('Base (first 4 dims): state vs control vs control_origin')
    plt.legend(ncol=2, fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(_out_dir / f'base_{j}.png')
    plt.close()

    # --- 腰部 + 头部电机：第 4~7 维（waist_height, waist_roll, head_rx, head_rz）---
    head_waist_names = ('waist_height', 'waist_roll', 'head_rx', 'head_rz')
    hw_colors = ('C0', 'C1', 'C2', 'C3')
    plt.figure(figsize=(10, 6))
    for tt in drop_t:
        plt.axvline(x=tt, color='k', linestyle='--', alpha=0.3)
    for hi, name in enumerate(head_waist_names):
        idx = 4 + hi
        c = hw_colors[hi]
        plt.plot(t, states[:, idx], label=f'state {name}', color=c)
        plt.plot(t, controls[:, idx], label=f'control {name}', color=c, linestyle='--', alpha=0.9)
        plt.plot(t, control_origins[:, idx], label=f'control_origin {name}', color=c, linestyle=':', alpha=0.75)
    plt.xlabel('Time step')
    plt.ylabel('Value')
    plt.title('Waist & head motors (dims 4–7): state vs control vs control_origin')
    plt.legend(ncol=2, fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(_out_dir / f'head_waist_{j}.png')
    plt.close()

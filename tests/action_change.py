import os
import csv
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_saver import *

import numpy as np
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

def pose_diff_7d(pose1, pose2):
    """
    计算 pose1 -> pose2 的相对位姿差

    pose1, pose2: (7,)
        [x, y, z, qw, qx, qy, qz]  (wxyz)

    return: (7,)
        [dx, dy, dz, dqw, dqx, dqy, dqz]  (wxyz)
    """
    pose1 = np.asarray(pose1, dtype=np.float64)
    pose2 = np.asarray(pose2, dtype=np.float64)

    # ---- position diff ----
    dp = pose2[:3] - pose1[:3]

    # ---- rotation diff ----
    q1 = pose1[3:7]  # wxyz
    q2 = pose2[3:7]

    # scipy 用 xyzw，需要转换
    q1_xyzw = np.array([q1[1], q1[2], q1[3], q1[0]])
    q2_xyzw = np.array([q2[1], q2[2], q2[3], q2[0]])

    r1 = R.from_quat(q1_xyzw)
    r2 = R.from_quat(q2_xyzw)

    r_diff = r2 * r1.inv()
    q_diff_xyzw = r_diff.as_quat()

    # 转回 wxyz
    q_diff = np.array([
        q_diff_xyzw[3],
        q_diff_xyzw[0],
        q_diff_xyzw[1],
        q_diff_xyzw[2],
    ])

    return np.concatenate([dp, q_diff])


# ----------------- 1. 加载 dataset -----------------
dataset_path = '/home/nvidia/Documents/ZED/sim/real_data/data_20260113_184014'
dataset_save_path = "/home/nvidia/Documents/ZED/sim/real_data/data_20260113_184014_re"
data_saver = DataSaver(dataset_path=dataset_save_path, features=ARM_FEATURES)
print("Loading dataset from:", dataset_path)

dataset = LeRobotDataset(repo_id='replay', root=dataset_path, video_backend='pyav')

episode_id = 0

for i in tqdm(range(len(dataset)), desc="保存数据"):
    current = dataset[i].copy()
    if episode_id != current["episode_index"]:
        data_saver.save_episode()

        episode_id = current["episode_index"]
        
        
    action = np.zeros(16)
    action [3] = action[11] = 1
    action[:7] = pose_diff_7d(current['observation.state'], pre['observation.state'])
    action[7] = current['control'][7]

    frame = {
            "observation.images.image_color": np.array(current['observation.images.image_color'], copy=False).transpose(1, 2, 0),
            "observation.images.image_depth": np.array(current['observation.images.image_depth'], copy=False).transpose(1, 2, 0),
            "observation.images.wrist_image_color": np.array(current['observation.images.wrist_image_color'], copy=False).transpose(1, 2, 0),
            "observation.images.wrist_image_depth": np.array(current['observation.images.wrist_image_depth'], copy=False).transpose(1, 2, 0),
            "observation.state": np.array(current['observation.state'], copy=False, dtype=np.float64),
            "action": np.array(action, copy=False, dtype=np.float64),
            "control": np.array(current['control'], copy=False, dtype=np.float64),
            "task": "task_grab"
        }
    data_saver.add_frame(frame)

data_saver.finalize()
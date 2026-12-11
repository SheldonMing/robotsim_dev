import os
import csv
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import sys
from pathlib import Path
ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(str(ROOT_DIR))

from IK.mink_IK import MinkIKKinematics
from utils.xr_rel import GripRelativeTracker
from utils.data_saver import DataSaver, ARM_FEATURES, LIBERO_FEATURES  # 假设ARM_FEATURES已定义
from utils.action_delta import compute_arm_action, compute_action, apply_action_to_state

# ----------------- 1. 加载 dataset -----------------
dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260121_191814'
new_dataset_path = dataset_path + '_re'
print("Loading dataset from:", dataset_path)

dataset = LeRobotDataset(repo_id='replay', root=dataset_path, video_backend='pyav')
data_saver = DataSaver(dataset_path=new_dataset_path)
frames = []
pre_state = None
episode_index = 0
control = dataset[0]["observation.state"]
for i in range(len(dataset)):
    current = dataset[i]
    if episode_index != current["episode_index"]:
        control = current["observation.state"]
        pre_state = None
        data_saver.save_episode()
        episode_index = current["episode_index"]
    if pre_state is None:
        pre_state = current["observation.state"]
        action = compute_action(current["observation.state"], pre_state)
    else:
        action = compute_action(current["observation.state"], pre_state)
        pre_state = current["observation.state"]

    control = apply_action_to_state(control, action)
    data_saver.add_frame({
                "observation.images.head_right": np.array(current["observation.images.head_right"], dtype=np.float64).transpose(1, 2, 0),  # eye_cam2
                "observation.images.head_left": np.array(current["observation.images.head_left"], dtype=np.float64).transpose(1, 2, 0),   # eye_cam1
                "observation.images.hand_right": np.array(current["observation.images.hand_right"], dtype=np.float64).transpose(1, 2, 0),   # eye_cam1
                "observation.images.hand_left": np.array(current["observation.images.hand_left"], dtype=np.float64).transpose(1, 2, 0),    # l_cam
                "observation.state": np.array(current["observation.state"], dtype=np.float64),
                "action": np.array(action, dtype=np.float64),
                "control": np.array(control, dtype=np.float64),
                "task": f"task_{i}"
            })
data_saver.save_episode()
data_saver.finalize()

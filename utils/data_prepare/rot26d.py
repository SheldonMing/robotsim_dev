import os
import csv
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import sys
from pathlib import Path
from tqdm import tqdm
ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(str(ROOT_DIR))

from IK.mink_IK import MinkIKKinematics
from utils.xr_rel import GripRelativeTracker
from utils.data_saver import DataSaver, ARM_FEATURES, LIBERO_FEATURES_6D  # 假设ARM_FEATURES已定义
from utils.action_delta import compute_arm_action, compute_action, apply_action_to_state, origin2rot6d, rot6d2origin, compute_action_6d, apply_action_to_state_6d



dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/pick_apple79_10hz_base'
src_path = dataset_path
dst_path =(src_path + "_6d")
print("Loading dataset from:", src_path)
dataset = LeRobotDataset(repo_id='replay', root=src_path, video_backend='pyav')
data_saver = DataSaver(dataset_path=dst_path, features=LIBERO_FEATURES_6D)
episode_index = 0
for i in tqdm(range(len(dataset))):
    current = dataset[i]
    if i == 0:
        state_prev = current["observation.state"]
    else:
        state_prev = dataset[i-1]["observation.state"]

    if episode_index != current["episode_index"]:
        data_saver.save_episode()
        episode_index = current["episode_index"]

    control = current["control"]
    action = current["action"]
    state = current["observation.state"]

    control_6d = origin2rot6d(control)
    action_6d = origin2rot6d(action)
    state_6d = origin2rot6d(state)
    state_prev_6d = origin2rot6d(state_prev)

    action_6d_computed = compute_action_6d(state_6d, state_prev_6d)
    # recon_action = apply_action_to_state_6d(state_prev_6d, action_6d)

    # recon_control = rot6d2origin(control_6d)
    # recon_action = rot6d2origin(action_6d)
    # recon_state = rot6d2origin(state_6d)

    data_saver.add_frame({
        "observation.images.head_right": np.array(current["observation.images.head_right"], dtype=np.float64).transpose(1, 2, 0),
        "observation.images.head_left": np.array(current["observation.images.head_left"], dtype=np.float64).transpose(1, 2, 0),
        "observation.images.hand_right": np.array(current["observation.images.hand_right"], dtype=np.float64).transpose(1, 2, 0),
        "observation.images.hand_left": np.array(current["observation.images.hand_left"], dtype=np.float64).transpose(1, 2, 0),
        "observation.state": np.array(state_6d, dtype=np.float64),
        "action": np.array(action_6d_computed, dtype=np.float64),
        "control": np.array(control_6d, dtype=np.float64),
        "task": f"task_{i}"
    })
data_saver.save_episode()
data_saver.finalize()
print("Saved 6D dataset to:", dst_path)
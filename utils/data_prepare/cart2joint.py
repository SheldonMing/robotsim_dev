from utils.data_saver import *
import os
import csv
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from IK.mink_IK import MinkIKKinematics

dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/merged_huanshou_base'
dataset = LeRobotDataset(repo_id='replay', root=dataset_path, video_backend='pyav')

data_saver = DataSaver(dataset_path=dataset_path + '_joint', features=LIBERO_FEATURES_JOINT)
episode_index = 0

XML_PATH = "assets/arm_0128_mink/nscene.xml"
URDF_PATH = "assets/arm_0128_mink/narm.xml"
SIM_XML_PATH = "/home/nvidia/Documents/ZED/sim/assets/arm_inverse_1211/arm.xml"
ROOT_DATA_DIR = "./real_data"
REPLAY_DATA_DIR = "/home/nvidia/Documents/ZED/sim/real_data/data_20260113_184014"
IK_POSITION_COST = 0.5
IK_ORIENTATION_COST = 0.1
IK_LM_DAMPING = 0.5

kinematics = MinkIKKinematics(
        urdf_path=URDF_PATH,
        xml_path=XML_PATH,
        base_link="base_link",
        ee_link="link6",
        ee_site="attachment_site",
        position_cost=IK_POSITION_COST,
        orientation_cost=IK_ORIENTATION_COST,
        lm_damping=IK_LM_DAMPING,
    )

for i in tqdm(range(len(dataset))):
    current = dataset[i]
    if episode_index != current["episode_index"]:
        data_saver.save_episode()
        episode_index = current["episode_index"]

    state = np.array(current["observation.state"], dtype=np.float64)
    action = np.array(current["action"], dtype=np.float64)
    control = np.array(current["control"], dtype=np.float64)

    state_joint = kinematics.inverse_kinematics(state)

    data_saver.add_frame({
        "observation.images.head_right": np.array(current["observation.images.head_right"], dtype=np.float64).transpose(1, 2, 0),
        "observation.images.head_left": np.array(current["observation.images.head_left"], dtype=np.float64).transpose(1, 2, 0),
        "observation.images.hand_right": np.array(current["observation.images.hand_right"], dtype=np.float64).transpose(1, 2, 0),
        "observation.images.hand_left": np.array(current["observation.images.hand_left"], dtype=np.float64).transpose(1, 2, 0),
        "observation.state": np.array(state_6d, dtype=np.float64),
        "action": np.array(action_6d, dtype=np.float64),
        "control": np.array(control_6d, dtype=np.float64),
        "task": f"task_{i}"
    })
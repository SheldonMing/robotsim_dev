import os
import csv
import numpy as np
import sys
import cv2
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from IK.mink_IK import MinkIKKinematics
from utils.data_saver import DataSaver, ARM_FEATURES, LIBERO_FEATURES, LIBERO_ROBOT_FEATURES  # 假设ARM_FEATURES已定义
from tqdm import tqdm
from utils.action_delta import compute_action, apply_action_to_state

# ----------------- 1. 加载 dataset -----------------
dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/merged_resampled_datasetcopy'
output_path = dataset_path + '_ikfk'
data_saver = DataSaver(dataset_path=output_path, features=LIBERO_ROBOT_FEATURES)
dataset = LeRobotDataset(repo_id='replay', root=dataset_path, video_backend='pyav')
print("Dataset loaded successfully. Number of frames:", len(dataset))

XML_PATH = "assets/arm_0128_mink/nscene.xml"
URDF_PATH = "assets/arm_0128_mink/narm.xml"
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

episode_index = 0
for i in tqdm(range(len(dataset))):
    frame = dataset[i]
    if frame['episode_index'] != episode_index:
        data_saver.save_episode()
        episode_index = frame['episode_index']

    control_action = np.array(frame['control']).copy()
    rightcontrol = control_action[8:15]
    leftcontrol = control_action[16:23]
    rightcontrol_angles =  kinematics.inverse_kinematics_from_xyz_wxyz(rightcontrol[:3], rightcontrol[3:],init_joints = np.array([0, 0, 0, 0, 0, 0]))[0]
    leftcontrol_angles =  kinematics.inverse_kinematics_from_xyz_wxyz(leftcontrol[:3], leftcontrol[3:],init_joints = np.array([0, 0, 0, 0, 0, 0]))[0]
    rightcontrol_ikfk = kinematics.forward_kinematics_xyz_quat(rightcontrol_angles)
    leftcontrol_ikfk = kinematics.forward_kinematics_xyz_quat(leftcontrol_angles)
    control_action[8:15] = rightcontrol_ikfk.tolist()
    control_action[16:23] = leftcontrol_ikfk.tolist()

    action = compute_action(control_action, np.array(frame["observation.state"]))

    data_saver.add_frame({
        "observation.images.head_right": (frame["observation.images.head_right"].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8),
        "observation.images.head_left": (frame["observation.images.head_left"].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8),
        "observation.images.head_depth": np.array(frame["observation.images.head_depth"], dtype=np.float64).transpose(1, 2, 0),
        "observation.images.hand_right": (frame["observation.images.hand_right"].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8),
        "observation.images.hand_right_depth": (frame["observation.images.hand_right_depth"].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8),
        "observation.images.hand_left": (frame["observation.images.hand_left"].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8),
        "observation.images.hand_left_depth": (frame["observation.images.hand_left_depth"].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8),
        "observation.state": np.array(frame["observation.state"], dtype=np.float64),
        "action": action,
        "control": np.array(control_action, dtype=np.float64),
        "control_origin": np.array(frame["control"], dtype=np.float64),
        "task": frame["task"]
    })
data_saver.save_episode()
data_saver.finalize()
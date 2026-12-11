import pandas as pd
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
from tqdm import tqdm

df = pd.read_parquet("/home/nvidia/Documents/ZED/sim/real_robot_data/merged_resampled_dataset copy/data/chunk-000/file-000.parquet")
col = df['observation.state']
control_col = df['control']
action_col = df['action']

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

for i in tqdm(range(len(col))):
    control_action = np.array(control_col[i]).copy()
    state = np.array(col[i])
    rightcontrol = control_action[8:15]
    leftcontrol = control_action[16:23]
    rightcontrol_angles =  kinematics.inverse_kinematics_from_xyz_wxyz(rightcontrol[:3], rightcontrol[3:],init_joints = np.array([0, 0, 0, 0, 0, 0]))[0]
    leftcontrol_angles =  kinematics.inverse_kinematics_from_xyz_wxyz(leftcontrol[:3], leftcontrol[3:],init_joints = np.array([0, 0, 0, 0, 0, 0]))[0]
    rightcontrol_ikfk = kinematics.forward_kinematics_xyz_quat(rightcontrol_angles)
    leftcontrol_ikfk = kinematics.forward_kinematics_xyz_quat(leftcontrol_angles)
    control_action[8:15] = rightcontrol_ikfk.tolist()
    control_action[16:23] = leftcontrol_ikfk.tolist()

    action = compute_action(control_action, state)
    action_col[i] = action

df['action'] = action_col
df.to_parquet("/home/nvidia/Documents/ZED/sim/real_robot_data/merged_resampled_dataset copy/data/chunk-000/file-000.parquet")
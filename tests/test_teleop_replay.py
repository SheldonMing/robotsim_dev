import sys
import os
import numpy as np
import mujoco
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IK.mink_IK import *

from envs.env import RobotController
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import time

if __name__ == "__main__":
    # 配置路径
    xml_path = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/nscene.xml"  # 替换为实际路径
    urdf_path = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/arm.urdf"  # 替换为实际路径
    kinematics = MinkIKKinematics(
        urdf_path=urdf_path,
        xml_path=xml_path,
        base_link="base_link",
        ee_link="link6",
        ee_site="attachment_site",
        position_cost = 0.3,
        orientation_cost = 0.1,
        lm_damping = 1,
    )

    DATASET_PATH = '/home/nvidia/Documents/ZED/sim/real_data/data_20260105_183641'

    dataset = LeRobotDataset(DATASET_PATH)
    dataset = LeRobotDataset(repo_id='replay', root=DATASET_PATH, video_backend='pyav')
    
    # 创建控制器实例
    model = mujoco.MjModel.from_xml_path(
        "/home/nvidia/Documents/ZED/sim/assets/arm_inverse_1211/arm.xml"
    )
    data = mujoco.MjData(model)

    # controller.step(dataset[0]['control'], delta_flag=False)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        for i in range(len(dataset)):
            action = dataset[i]['control']
            first_iks = kinematics.inverse_kinematics_from_xyz_wxyz(
                action[0:3],
                action[3:7],
                filter_limits=False,
                filter_ls=False,
                debug=False,
                init_joints=np.zeros(6),  # 使用默认初始值，与 arm_panda.py 的初始化逻辑对应
                dt=0.02,
            )
            data.qpos[0:6] = first_iks[0]
            data.qvel[0:6] = np.zeros(6)
            mujoco.mj_step(model, data)
            viewer.sync()
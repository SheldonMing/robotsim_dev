import sys
import os
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.env import RobotController
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import time

if __name__ == "__main__":
    # 配置路径
    XML_PATH = "assets/wheel_robot_1211/robot_wheel.xml"
    URDF_PATH = r"assets/arm_inverse_1211/arm.urdf"
    DATASET_PATH = 'data/data_20251226_131710'

    dataset = LeRobotDataset(DATASET_PATH)
    dataset = LeRobotDataset(repo_id='replay', root=DATASET_PATH, video_backend='pyav')
    
    # 创建控制器实例
    controller = RobotController(XML_PATH, URDF_PATH, socket_flag=False, save_flag=False)
    print('start!')

    # controller.step(dataset[0]['control'], delta_flag=False)
    for i in range(1):
        # controller.reset()
        obs, reward, done, success_flag = controller.step(np.zeros(7), delta_flag=True)  # 运行1000步
        # controller.save_episode()
        controller.finalize()

        # head_right = obs["rgb"][2]
        # head_left = obs["rgb"][1]
        # hand_right = obs["rgb"][3]
        # hand_left = obs["rgb"][4]
        # state = obs['state']

    # for i in range(len(dataset)):
    #     controller.step(dataset[i]['control'], delta_flag=False)  # 运行1000步
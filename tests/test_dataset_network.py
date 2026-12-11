import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.env import RobotController
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import time
import numpy as np
from scipy.spatial.transform import Rotation as R
from utils.network_utils import WebsocketClientPolicy
import torch


if __name__ == "__main__":
    # 配置路径
    # DATASET_PATH = sys.argv[1]
    DATASET_PATH = "/home/nvidia/Documents/ZED/sim/real_data/data_20260107_175233"
    DATASET_PATH = "/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260126_203948_mix"

    # dataset = LeRobotDataset(DATASET_PATH)
    dataset = LeRobotDataset(repo_id='replay', root=DATASET_PATH, video_backend='pyav')
    policy = WebsocketClientPolicy(port=8765)

    start = time.time()
    print("len(dataset):", len(dataset))
    for i in range(len(dataset)):
        obs = dataset[i]
        for k, v in obs.items():
            if isinstance(v, torch.Tensor):
                obs[k] = v.numpy()
                pass
            pass
        start = time.time()
        action = policy.act(obs)
        end = time.time()
        print(end - start)
        print(action.shape)
        
        pass

    # for i in range(len(dataset)):
    #     controller.step(dataset[i]['control'], delta_flag=False)  # 运行1000步
import numpy as np
import cv2
from tqdm import tqdm
from datetime import datetime
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from scipy.spatial.transform import Rotation as R, Slerp
from typing import Dict, List, Tuple, Optional, Sequence
import matplotlib.pyplot as plt
from pathlib import Path
import sys 
sys.path.append('/home/nvidia/Documents/ZED/sim/utils')
sys.path.append('/home/nvidia/Documents/ZED/sim')
# TODO hard code path
from utils.network_utils import WebsocketClientPolicy
from loguru import logger

DATASET_PATH = "/home/nvidia/Documents/ZED/sim/real_robot_data/merged_resampled_dataset"

policy_cli = WebsocketClientPolicy(port=8765)

def test_model_robust():
    ds_idx = 0
    dataset = LeRobotDataset(repo_id='replay', root=DATASET_PATH, video_backend='pyav')
    temp = dataset[ds_idx]
    # 先把每个字段转成 np.array（或 tensor）
    frame = {
        "observation.images.head_right": np.array(temp['observation.images.head_right']),
        "observation.images.head_left": np.array(temp['observation.images.head_left']),
        "observation.images.hand_right": np.array(temp['observation.images.hand_right']),
        "observation.images.hand_left": np.array(temp['observation.images.hand_left']),
        "observation.state": np.array(temp['observation.state']),
        # "action": np.array(temp['action']),
        # "control": np.array(temp['control']),
        "idx": ds_idx,
        "task": "task_grab"
    }
    
    action = np.array(policy_cli.act(frame))
    logger.info(f'action {action}')
    
    # for i in range(10):
    #     sample = dataset[i]
    #     print(sample['observation.images.head_right'].shape)
    #     print(sample['observation.state'].shape)
    #     print(sample['action'].shape)
    #     break
    
if __name__ == '__main__':
    test_model_robust()

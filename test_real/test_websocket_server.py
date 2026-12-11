from loguru import logger
import pickle
import zmq
import json
import time
import numpy as np
import threading
import logging
from typing import Dict, Any
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.network_utils import WebsocketClientPolicy


DATA_PATH = "/opt/project/robosim/real_robot_data/replay_data_20260401_192146"
policy = WebsocketClientPolicy(port=8765)
# policy = WebsocketClientPolicy(host="connect.bjb1.seetacloud.com", port=19137)

# Load obs from pickle file
# obs_pkl_path = "/home/nvidia/Documents/ZED/sim/tests/dataset/frame_16.pkl"
# with open(obs_pkl_path, "rb") as f:
#     obs = pickle.load(f)
# logger.info("Loaded obs from {}", obs_pkl_path)
 
dataset = LeRobotDataset(repo_id='replay', root=DATA_PATH, video_backend='pyav')

# print(obs.keys())
# for ob_key in obs.keys():
#     if type(obs[ob_key]) is np.ndarray:
#         logger.info("obs {}, shape {}, type {}", ob_key,
#                     obs[ob_key].shape, type(obs[ob_key]))
#     else:
#         logger.info("obs {}, type {}", ob_key, type(obs[ob_key]))

# print(f'obs task {obs["task"]}')
temp = dataset[0]

frame = {
    "observation.images.head_right": np.array(temp['observation.images.head_right']),
    "observation.images.head_left": np.array(temp['observation.images.head_left']),
    "observation.images.hand_right": np.array(temp['observation.images.hand_right']),
    "observation.images.hand_left": np.array(temp['observation.images.hand_left']),
    "observation.state": np.array(temp['observation.state']),
    "action": np.array(temp['action']),
    "control": np.array(temp['control']),
    "idx": 0,
    "task": "task_grab"
}

print(f'dataset task {temp["task"]}')

print(f'frame keys {frame.keys()}')
for f_key in frame.keys():
    if type(frame[f_key]) is np.ndarray:
        logger.info("frame {}, shape {}, type {}", f_key,
                    frame[f_key].shape, type(frame[f_key]))
    else:
        logger.info("frame {}, type {}", f_key, type(frame[f_key]))

# obs['observation.images.head_left'] = obs['observation.images.head_left'].reshape(256, 256, 3)
infer_actions = policy.act(frame)
infer_actions = infer_actions.numpy()
logger.info("infer_actions {}", infer_actions[:3,:])

# obs['task'] = 'task_0'
# infer_actions = policy.act(obs)
# infer_actions = infer_actions.numpy()
# logger.info("infer_actions {}", infer_actions[:3,:])



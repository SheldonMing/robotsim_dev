import os
import csv
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import cv2

# ----------------- 1. 加载 dataset -----------------
dataset_path = '/home/nvidia/Documents/ZED/sim/real_data/data_20260113_184014_re'
dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260121_181052'
dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260126_180321_2'
dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260126_203948_mix'
dataset_path = '/home/nvidia/Documents/ZED/sim/real_data/test_data_20260205_232714'
dataset_path = '/home/nvidia/Documents/ZED/datasets/data-20260206'
print("Loading dataset from:", dataset_path)

dataset = LeRobotDataset(repo_id='replay', root=dataset_path, video_backend='pyav', episodes=[1])
print("Dataset loaded successfully. Number of frames:", len(dataset))
# dataset_2 = LeRobotDataset(repo_id='replay', root=dataset_path, video_backend='pyav', episodes=[0])
first_frame = dataset[0]
print(first_frame.keys())

obs = first_frame['observation.state']
head_frame = first_frame['observation.images.head_left']
print(f'obs {obs}')
head_image = head_frame.numpy() * 256
head_image = np.transpose(head_image, (1, 2, 0)).astype(np.uint8)
# 
cv2.imwrite('/tmp/head_image.png', head_image)
# cv2.imshow('head_image', head_image)
# 2 0 1

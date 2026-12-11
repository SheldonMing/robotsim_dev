import os
import csv
import numpy as np
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datetime import datetime
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from utils.data_saver import DataSaver
import cv2
import tqdm
from tqdm import tqdm

# ----------------- 1. 加载 dataset -----------------
dataset_path1 = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260126_171714_10'
dataset_path2 = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260126_174729_4'
dataset_path3 = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260126_180321_2'

dataset1 = LeRobotDataset(repo_id='replay', root=dataset_path1, video_backend='pyav')
dataset2 = LeRobotDataset(repo_id='replay', root=dataset_path2, video_backend='pyav')
dataset3 = LeRobotDataset(repo_id='replay', root=dataset_path3, video_backend='pyav')

ROOT_DATA_DIR = "./real_robot_data"  # 数据根目录（相对路径），也可设为绝对路径如 "/home/user/data"

# 2. 自动创建根目录（避免路径不存在报错）
os.makedirs(ROOT_DATA_DIR, exist_ok=True)

# 3. 生成带时间戳的数据集路径（解决浮点数路径问题，易读易管理）
# 方式1：可读时间戳（如 "recorded_data_robot_1211_20251218_153000"）
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 年-月-日_时-分-秒
dataset_save_path = os.path.join(
    ROOT_DATA_DIR, 
    f"data_{timestamp}_mix"  # 拼接时间戳，避免文件覆盖
)
data_saver = DataSaver(dataset_path=dataset_save_path)

episode_index = 0
for i in tqdm(range(len(dataset1)), desc="保存数据"):
    current = dataset1[i].copy()
    if episode_index != current["episode_index"]:
        data_saver.save_episode()
        episode_index = current["episode_index"]
    state = np.array(current["observation.state"], dtype=np.float64)
    action = np.array(current["action"], dtype=np.float64)
    control = np.array(current["control"], dtype=np.float64)
    data_saver.add_frame({
                "observation.images.head_right": np.array(current["observation.images.head_right"]).transpose(1,2,0),  # eye_cam2
                "observation.images.head_left": np.array(current["observation.images.head_left"]).transpose(1,2,0),   # eye_cam1
                "observation.images.hand_right": np.array(current["observation.images.hand_right"] ).transpose(1,2,0),   # eye_cam1
                "observation.images.hand_left": np.array(current["observation.images.hand_left"]).transpose(1,2,0),    # l_cam
                "observation.state": state,
                "action": action,
                "control": control,
                "task": f"task_{episode_index}"
            })

data_saver.save_episode()
episode_index = 0
for i in tqdm(range(len(dataset2)), desc="保存数据"):
    current = dataset2[i].copy()
    if episode_index != current["episode_index"]:
        data_saver.save_episode()
        episode_index = current["episode_index"]
    state = np.array(current["observation.state"], dtype=np.float64)
    action = np.array(current["action"], dtype=np.float64)
    control = np.array(current["control"], dtype=np.float64)
    data_saver.add_frame({
                "observation.images.head_right": np.array(current["observation.images.head_right"]).transpose(1,2,0),  # eye_cam2
                "observation.images.head_left": np.array(current["observation.images.head_left"]).transpose(1,2,0),   # eye_cam1
                "observation.images.hand_right": np.array(current["observation.images.hand_right"]).transpose(1,2,0),   # eye_cam1
                "observation.images.hand_left": np.array(current["observation.images.hand_left"]).transpose(1,2,0),    # l_cam
                "observation.state": state,
                "action": action,
                "control": control,
                "task": f"task_{episode_index}"
            })

data_saver.save_episode()

episode_index = 0
for i in tqdm(range(len(dataset3)), desc="保存数据"):
    current = dataset3[i].copy()
    if episode_index != current["episode_index"]:
        data_saver.save_episode()
        episode_index = current["episode_index"]
    state = np.array(current["observation.state"], dtype=np.float64)
    action = np.array(current["action"], dtype=np.float64)
    control = np.array(current["control"], dtype=np.float64)
    data_saver.add_frame({
                "observation.images.head_right": np.array(current["observation.images.head_right"]).transpose(1,2,0),  # eye_cam2
                "observation.images.head_left": np.array(current["observation.images.head_left"]).transpose(1,2,0),   # eye_cam1
                "observation.images.hand_right": np.array(current["observation.images.hand_right"]).transpose(1,2,0),   # eye_cam1
                "observation.images.hand_left": np.array(current["observation.images.hand_left"]).transpose(1,2,0),    # l_cam
                "observation.state": state,
                "action": action,
                "control": control,
                "task": f"task_{episode_index}"
            })

data_saver.save_episode()
data_saver.finalize()
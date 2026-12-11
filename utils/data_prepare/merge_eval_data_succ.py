"""
根据 labels.csv 合并 real_data 目录下的数据集
每个轨迹最后一帧的 is_success 字段设为 labels.csv 中的 success flag
"""

import os
import sys
import csv
import shutil
import numpy as np
from tqdm import tqdm
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import time

ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(str(ROOT_DIR))
from utils.data_saver import DataSaver, LIBERO_FEATURES_6D

# ================= 配置 =================
DATA_DIR = "/home/nvidia/Documents/ZED/sim/real_data"
LABELS_CSV = "/home/nvidia/Documents/ZED/sim/real_data/labels_03_12.csv"
OUT_DATASET_PATH = "/home/nvidia/Documents/ZED/sim/real_data/merged_replay_for_rl_0318_succ2"
# =======================================


def read_labels_csv(labels_path: str):
    """
    读取 labels.csv 文件
    
    Args:
        labels_path: labels.csv 文件路径
        
    Returns:
        dict: {traj_id: success} 的字典
    """
    labels = {}
    with open(labels_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            traj_id = row['traj_id']
            success = int(row['sucess'])
            labels[traj_id] = success
    return labels


def get_dataset_paths_from_labels(data_dir: str, labels_path: str, only_success: bool = True):
    """
    根据 labels.csv 获取数据集路径和对应的 success flag
    
    Args:
        data_dir: 数据目录路径
        labels_path: labels.csv 文件路径
        only_success: 是否只返回成功的数据集 (success=1)
        
    Returns:
        list: [(dataset_path, success_flag), ...] 的列表
    """
    labels = read_labels_csv(labels_path)
    dataset_info = []
    
    for traj_id, success in labels.items():
        # 如果 only_success=True，则只处理成功的数据集
        if only_success and success != 1:
            continue
            
        folder_path = os.path.join(data_dir, traj_id)
        if os.path.isdir(folder_path):
            dataset_info.append((folder_path, success))
        else:
            print(f"[警告] 文件夹不存在: {folder_path}")
    
    return dataset_info


def copy_success_datasets(data_dir: str, labels_path: str, out_dir: str):
    """
    只拷贝成功的数据集文件夹到目标目录，不进行合并
    
    Args:
        data_dir: 源数据目录路径
        labels_path: labels.csv 文件路径
        out_dir: 目标输出目录
    """
    # 获取成功的数据集
    dataset_info = get_dataset_paths_from_labels(data_dir, labels_path, only_success=True)
    
    print(f"从 labels.csv 筛选到 {len(dataset_info)} 个成功的数据集 (success=1)")
    
    # 创建输出目录
    os.makedirs(out_dir, exist_ok=True)
    
    for i, (dataset_path, success_flag) in enumerate(dataset_info, 1):
        folder_name = Path(dataset_path).name
        dest_path = os.path.join(out_dir, folder_name)
        
        print(f"[{i}/{len(dataset_info)}] 拷贝: {folder_name} -> {dest_path}")
        
        # 如果目标已存在，先删除
        if os.path.exists(dest_path):
            shutil.rmtree(dest_path)
        
        # 拷贝整个文件夹
        shutil.copytree(dataset_path, dest_path)
    
    print(f"\n完成! 共拷贝 {len(dataset_info)} 个成功数据集到: {out_dir}")


def process_one_dataset(dataset_path: str, success_flag: int, saver: DataSaver):
    """
    处理单个数据集（每个数据集只有一条轨迹），合并到 saver 中
    
    Args:
        dataset_path: 数据集路径
        success_flag: 该数据集的 success 标记 (0 或 1)
        saver: DataSaver 实例
    """
    data = LeRobotDataset(
        repo_id="replay",
        root=dataset_path,
        # vcodec="h264",
        video_backend="torchcodec",
    )

    total_frames = len(data)
    for idx in tqdm(range(total_frames), desc=f"Processing {Path(dataset_path).name}", unit="frame"):
        frame = data[idx]
        
        # 最后一帧设置 is_success 为 success_flag，其他帧为 0
        is_last_frame = (idx == total_frames - 1)
        is_success_value = success_flag if is_last_frame else 0
        
        saver.add_frame({
            "observation.images.head_right": np.asarray(
                frame["observation.images.head_right"]
            ).transpose(1, 2, 0),
            "observation.images.head_left": np.asarray(
                frame["observation.images.head_left"]
            ).transpose(1, 2, 0),
            "observation.images.head_depth": np.asarray(
                frame["observation.images.head_depth"]
            ).transpose(1, 2, 0),
            "observation.images.hand_right": np.asarray(
                frame["observation.images.hand_right"]
            ).transpose(1, 2, 0),
            "observation.images.hand_right_depth": np.asarray(
                frame["observation.images.hand_right_depth"]
            ).transpose(1, 2, 0),
            "observation.images.hand_left": np.asarray(
                frame["observation.images.hand_left"]
            ).transpose(1, 2, 0),
            "observation.images.hand_left_depth": np.asarray(
                frame["observation.images.hand_left_depth"]
            ).transpose(1, 2, 0),
            "observation.state": np.asarray(
                frame["observation.state"], dtype=np.float64
            ),
            "action": np.zeros((28,), dtype=np.float64),
            "control": np.asarray(
                frame["control"], dtype=np.float64
            ),
            "control_origin": np.asarray(
                frame["control_origin"], dtype=np.float64
            ),
            "task": frame["task"],
            "is_success": np.array([is_success_value], dtype=np.float64),
            "is_teleop": np.array([0], dtype=np.float64),  # 预测数据，非遥操作
        })

    saver.save_episode()


# ================= 主入口 =================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="合并或拷贝成功的数据集")
    parser.add_argument("--mode", type=str, default="merge", choices=["merge", "copy"],
                        help="运行模式: merge=合并数据集, copy=只拷贝文件夹")
    args = parser.parse_args()
    
    start = time.time()
    
    if args.mode == "copy":
        # 只拷贝成功的数据集文件夹，不合并
        copy_success_datasets(DATA_DIR, LABELS_CSV, OUT_DATASET_PATH)
    else:
        # 合并成功的数据集
        # 获取 labels.csv 中成功的数据集路径 (只处理 success=1 的数据集)
        dataset_info = get_dataset_paths_from_labels(DATA_DIR, LABELS_CSV, only_success=True)
        
        print(f"从 labels.csv 筛选到 {len(dataset_info)} 个成功的数据集 (success=1)")
        
        saver = DataSaver(
            dataset_path=OUT_DATASET_PATH,
            features=LIBERO_FEATURES_6D,
        )

        total_datasets = len(dataset_info)
        for i, (dataset_path, success_flag) in enumerate(dataset_info, 1):
            print(f"\n[{i}/{total_datasets}] 处理数据集: {Path(dataset_path).name} (success={success_flag})")
            process_one_dataset(dataset_path, success_flag, saver)
            print(f"  -> 已保存 {i} 条轨迹")

        saver.finalize()
        print(f"\n共合并 {len(dataset_info)} 个成功数据集到: {OUT_DATASET_PATH}")
    
    end = time.time()
    print(f"耗时 {end - start:.2f} 秒")

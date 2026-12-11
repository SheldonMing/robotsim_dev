"""
从 LeRobot 3.0 数据集中提取每条轨迹的第一帧/最后一帧图片

功能：
1. 加载 LeRobot 3.0 格式的数据集
2. 遍历每条轨迹（episode）
3. 提取每条轨迹第一帧或最后一帧的 observation.images.head_left 图片
4. 保存到临时目录
"""

import os
import sys
import json
import tempfile
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

# 添加项目根目录到路径
ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(str(ROOT_DIR))

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def _load_dataset_info(dataset_path: str, image_key: str):
    """
    加载数据集元数据并校验，返回 (info, total_episodes) 或 (None, 0)。
    """
    if not os.path.exists(dataset_path):
        print(f"[错误] 数据集路径不存在: {dataset_path}")
        return None, 0

    info_path = os.path.join(dataset_path, "meta", "info.json")
    if not os.path.exists(info_path):
        print(f"[错误] info.json 不存在: {info_path}")
        return None, 0

    with open(info_path, 'r') as f:
        info = json.load(f)

    total_episodes = info.get("total_episodes", 0)
    print(f"数据集版本: {info.get('codebase_version', 'unknown')}")
    print(f"总轨迹数: {total_episodes}")

    features = info.get("features", {})
    if image_key not in features:
        print(f"[错误] 图片特征 '{image_key}' 不存在于数据集中")
        print(f"可用的特征: {list(features.keys())}")
        return None, 0

    return info, total_episodes


def _save_image_tensor(image_tensor, output_path: str):
    """
    将 LeRobot 图片 tensor (C, H, W) float [0,1] 转为 BGR uint8 并保存。
    """
    image_np = image_tensor.numpy()
    if image_np.max() <= 1.0:
        image_np = image_np * 255
    image_np = np.transpose(image_np, (1, 2, 0)).astype(np.uint8)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, image_bgr)


def extract_first_frames(dataset_path: str, output_dir: str = None, image_key: str = "observation.images.head_left"):
    """
    从 LeRobot 数据集中提取每条轨迹的第一帧图片
    
    Args:
        dataset_path: 数据集路径
        output_dir: 输出目录，默认为系统临时目录
        image_key: 图片特征名，默认为 "observation.images.head_left"
    
    Returns:
        output_dir: 图片保存目录
    """
    info, total_episodes = _load_dataset_info(dataset_path, image_key)
    if info is None:
        return None

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="lerobot_first_frames_")
    else:
        os.makedirs(output_dir, exist_ok=True)

    print(f"输出目录: {output_dir}")
    print(f"图片特征: {image_key}")
    print()

    saved_count = 0

    for episode_idx in tqdm(range(total_episodes), desc="提取首帧"):
        try:
            dataset = LeRobotDataset(
                repo_id='replay',
                root=dataset_path,
                video_backend='torchcodec',
                episodes=[episode_idx]
            )

            if len(dataset) == 0:
                print(f"  [警告] Episode {episode_idx} 为空，跳过")
                continue

            first_frame = dataset[0]

            if image_key not in first_frame:
                print(f"  [警告] Episode {episode_idx} 第一帧没有 '{image_key}'，跳过")
                continue

            output_path = os.path.join(output_dir, f"episode_{episode_idx:04d}_first_frame.png")
            _save_image_tensor(first_frame[image_key], output_path)
            saved_count += 1

        except Exception as e:
            print(f"  [错误] Episode {episode_idx} 处理失败: {e}")
            continue

    print()
    print(f"完成！共保存 {saved_count}/{total_episodes} 张首帧图片")
    print(f"图片保存位置: {output_dir}")

    return output_dir


def extract_last_frames(dataset_path: str, output_dir: str = None, image_key: str = "observation.images.head_left"):
    """
    从 LeRobot 数据集中提取每条轨迹的最后一帧图片
    
    Args:
        dataset_path: 数据集路径
        output_dir: 输出目录，默认为系统临时目录
        image_key: 图片特征名，默认为 "observation.images.head_left"
    
    Returns:
        output_dir: 图片保存目录
    """
    info, total_episodes = _load_dataset_info(dataset_path, image_key)
    if info is None:
        return None

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="lerobot_last_frames_")
    else:
        os.makedirs(output_dir, exist_ok=True)

    print(f"输出目录: {output_dir}")
    print(f"图片特征: {image_key}")
    print()

    saved_count = 0

    for episode_idx in tqdm(range(total_episodes), desc="提取末帧"):
        try:
            dataset = LeRobotDataset(
                repo_id='replay',
                root=dataset_path,
                video_backend='torchcodec',
                episodes=[episode_idx]
            )

            if len(dataset) == 0:
                print(f"  [警告] Episode {episode_idx} 为空，跳过")
                continue

            last_frame = dataset[len(dataset) - 1]

            if image_key not in last_frame:
                print(f"  [警告] Episode {episode_idx} 最后一帧没有 '{image_key}'，跳过")
                continue

            output_path = os.path.join(output_dir, f"episode_{episode_idx:04d}_last_frame.png")
            _save_image_tensor(last_frame[image_key], output_path)
            saved_count += 1

        except Exception as e:
            print(f"  [错误] Episode {episode_idx} 处理失败: {e}")
            continue

    print()
    print(f"完成！共保存 {saved_count}/{total_episodes} 张末帧图片")
    print(f"图片保存位置: {output_dir}")

    return output_dir


def main():
    # 数据集路径
    dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/mixed_sofa_right_58_delta_action'
    dataset_path = '/home/nvidia/zouxiaochuan/datasets/light_soft_right_add_fail_29_delta_action'
    dataset_path = '/home/nvidia/zouxiaochuan/datasets/mixed_sofa_right_58_v2_delta_action'
    dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/mixed_pick_flip_sofa_110_v2'
    dataset_path = '/opt/project/robosim/real_robot_paomo_data/merged/merged_0404_0406_117'
    dataset_path = "/opt/project/robosim/real_robot_data/data_20260404_113734"
    dataset_path = "/opt/project/robosim/real_robot_paomo_data/data_20260406_150552_10"
    dataset_path = "/opt/project/robosim/real_robot_paomo_data/merged/merged_0404_0406_125"
    
    dataset_path = "/opt/project/robosim/real_robot_paomo_data/data_merged_50"
    dataset_path = "/opt/project/robosim/real_robot_paomo_data/data_20260407_232658_35"
    dataset_path = "/opt/project/robosim/real_robot_paomo_data/data_20260409_171813_merged"
    # 图片特征名
    image_key = 'observation.images.head_left'
    
    # 提取首帧
    first_dir = extract_first_frames(
        dataset_path=dataset_path,
        output_dir=None,
        image_key=image_key
    )
    
    if first_dir:
        print(f"\n首帧图片查看命令:")
        print(f"  ls {first_dir}")
        print(f"  eog {first_dir}/episode_0000_first_frame.png")

    # 提取末帧
    last_dir = extract_last_frames(
        dataset_path=dataset_path,
        output_dir=None,
        image_key=image_key
    )
    
    if last_dir:
        print(f"\n末帧图片查看命令:")
        print(f"  ls {last_dir}")
        print(f"  eog {last_dir}/episode_0000_last_frame.png")


if __name__ == "__main__":
    main()

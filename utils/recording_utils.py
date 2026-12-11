from __future__ import annotations

import copy
import os
from datetime import datetime

import cv2
import numpy as np

from utils.data_saver import DataSaver, LIBERO_FEATURES_6D
from utils.image_util import resize_pad_square


def _depth_to_rgb_u8(depth: np.ndarray) -> np.ndarray:
    """
    将单通道深度（uint16 / float）转为 uint8 RGB 伪彩色图，供视频编码与 LeRobot 读取。
    与 camera.ros_camera.RosCamera.visualize_depth 一致：min-max 归一化 + JET。
    """
    d = np.asarray(depth)
    if d.ndim == 3:
        if d.shape[2] >= 3:
            return cv2.cvtColor(d, cv2.COLOR_BGR2RGB)
        d = d[:, :, 0]
    d = d.astype(np.float32)
    if not np.isfinite(d).any():
        return np.zeros((d.shape[0], d.shape[1], 3), dtype=np.uint8)
    d_norm = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX)
    d_u8 = np.clip(d_norm, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(d_u8, cv2.COLORMAP_JET)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def init_data_saver(
    root_data_dir: str = "./real_robot_data",
    dataset_prefix: str = "data",
    extra_features: dict | None = None,
) -> DataSaver:
    os.makedirs(root_data_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(root_data_dir, f"{dataset_prefix}_{timestamp}")
    features = copy.deepcopy(LIBERO_FEATURES_6D)
    if extra_features:
        features.update(copy.deepcopy(extra_features))
    return DataSaver(dataset_path=save_path, features=features, streaming_encoding=True)


def build_frame_data_from_ros_images(
    images: dict,
    state: np.ndarray,
    action: np.ndarray,
    control: np.ndarray,
    control_origin: np.ndarray,
    task_id: int,
    *,
    is_teleop: bool,
    task_prefix: str = "task",
) -> dict:
    def get_or_zeros(key: str) -> np.ndarray:
        img = images.get(key)
        if img is None:
            return np.zeros((256, 256, 3), dtype=np.uint8)
        img = resize_pad_square(img, 256)
        # compressedDepth 解码为 16-bit 单通道，数值在毫米量级，不能直接当 BGR 用；
        # 否则编码器 / torchvision 会报「期望 [0,255] 或 float [0,1]」类错误。
        is_depth_key = "depth" in key
        looks_like_depth = (
            img.ndim == 2 and img.dtype in (np.uint16, np.float32, np.float64)
        )
        if is_depth_key or looks_like_depth:
            return _depth_to_rgb_u8(img)
        # 彩色：RosCamera 对 JPEG 解码为 BGR
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    return {
        "observation.images.head_left": get_or_zeros("head_color_image"),
        "observation.images.head_right": get_or_zeros("head_color_image"),
        "observation.images.head_depth": get_or_zeros("head_depth_image"),
        "observation.images.hand_left": get_or_zeros("left_arm_color_image"),
        "observation.images.hand_left_depth": get_or_zeros("left_arm_depth_image"),
        "observation.images.hand_right": get_or_zeros("right_arm_color_image"),
        "observation.images.hand_right_depth": get_or_zeros("right_arm_depth_image"),
        "observation.state": state,
        "action": action,
        "control": control,
        "control_origin": control_origin,
        "is_success": np.array([0], dtype=np.float64),
        "is_teleop": np.array([1 if is_teleop else 0], dtype=np.float64),
        "task": f"{task_prefix}_{task_id}",
    }


def save_episode_frames(
    data_saver: DataSaver,
    frames: list[dict],
    *,
    mark_last_success: bool = True,
    parallel_encoding: bool = True,
) -> None:
    if not frames:
        return
    last_idx = len(frames) - 1
    for idx, frame in enumerate(frames):
        if mark_last_success and idx == last_idx:
            frame["is_success"] = np.array([1], dtype=np.float64)
        data_saver.add_frame(frame)
    data_saver.save_episode(parallel_encoding=parallel_encoding)

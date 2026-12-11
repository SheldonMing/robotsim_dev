from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from camera.camera_config import RosCameraConfig
from camera.ros_camera import RosCamera


@dataclass
class RosCameraManagerConfig:
    """高层相机配置，只关心“部位 + 数据类型”对应的 topic。"""
    head_color_topic: str
    head_depth_topic: str
    left_arm_color_topic: str
    right_arm_color_topic: str
    right_arm_depth_topic: str
    left_arm_depth_topic: str

    def to_ros_camera_config(self) -> RosCameraConfig:
        """转换为底层 RosCameraConfig，仅做 topic -> obs_name 的映射。"""
        return RosCameraConfig(
            topic_mappings={
                self.head_color_topic: "head_color_image",
                self.head_depth_topic: "head_depth_image",
                self.left_arm_color_topic: "left_arm_color_image",
                self.right_arm_color_topic: "right_arm_color_image",
                self.right_arm_depth_topic: "right_arm_depth_image",
                self.left_arm_depth_topic: "left_arm_depth_image",
            },
            fps = 15
        )


class RosCameraManager:
    """
    只按“部位”划分的 ROS 相机管理器。

    - 初始化时传入各个部位/类型对应的 topic
    - 内部用 RosCamera 订阅
    - 对外只暴露 get_images()，返回:
      {
        "head_depth_image": np.ndarray,
        "left_arm_color_image": np.ndarray,
        "right_arm_color_image": np.ndarray,
        "right_arm_depth_image": np.ndarray,
        "left_arm_depth_image": np.ndarray,
      }
    """

    def __init__(self, config: RosCameraManagerConfig) -> None:
        ros_cfg = config.to_ros_camera_config()
        self._camera = RosCamera(ros_cfg)
        self._connected = False

    # -------- 生命周期 --------
    def connect(self) -> None:
        if self._connected:
            return
        self._camera.connect()
        self._camera.start()  # 启动共享 spin 线程
        self._connected = True

    def disconnect(self) -> None:
        if not self._connected:
            return
        self._camera.disconnect()
        self._connected = False

    # -------- 数据获取 --------
    def get_images(self) -> Dict[str, np.ndarray]:
        """
        获取最新的一帧图像，键为“部位+类型”的 obs_name。

        例如:
            imgs = cam_mgr.get_images()
            head_depth = imgs.get("head_depth_image")
            left_color = imgs.get("left_arm_color_image")
        """
        return self._camera.get_images()


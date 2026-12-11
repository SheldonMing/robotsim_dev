#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试 RosCameraManager 的用例
"""

import sys
import time
import cv2
import numpy as np
from loguru import logger

sys.path.insert(0, "/opt/project/robosim")

from teleop.ros_camera_manager import RosCameraManager, RosCameraManagerConfig


def test_ros_camera_manager():
    """测试 RosCameraManager 基本功能"""
    
    # 配置 topic (根据实际 ROS topic 修改)
    config = RosCameraManagerConfig(
        head_color_topic="/phi/camera/head/color/image_raw/compressed",
        head_depth_topic="/phi/camera/head/depth/image_raw/compressedDepth",
        right_arm_color_topic="/phi/camera/right_arm/color/image_raw/compressed",
        right_arm_depth_topic="/phi/camera/right_arm/depth/image_rect_raw/compressedDepth",
        left_arm_color_topic="/phi/camera/left_arm/color/image_raw/compressed",
        left_arm_depth_topic="/phi/camera/left_arm/depth/image_rect_raw/compressedDepth",
    )
    
    print("Creating RosCameraManager...")
    manager = RosCameraManager(config)
    
    print("Connecting...")
    manager.connect()
    
    # 等待订阅建立
    time.sleep(1.0)
    
    try:
        print("Starting image capture loop (press Ctrl+C to stop)...")
        frame_count = 0
        
        while frame_count < 10:
            images = manager.get_images()
            frame_count += 1
            
            print(f"\n--- Frame {frame_count} ---")
            
            # 打印获取到的图像信息
            for name, img in images.items():
                if img is not None:
                    print(f"  {name}: shape={img.shape}, dtype={img.dtype}")
                    print(f"{name}: shape={img.shape}")
                    logger.info(f"save {name} to /tmp/{name}.jpg")
                    cv2.imwrite(f"/tmp/test_img/{name}.jpg", img)
                else:
                    print(f"  {name}: None")
            
            time.sleep(0.1)  # 10Hz
        
        time.sleep(2)    
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        manager.disconnect()
        print("Disconnected")




if __name__ == "__main__":
    test_ros_camera_manager()

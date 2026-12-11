"""
RosCamera 单元测试
测试 get_images 及相关逻辑
"""

import sys
import pytest
import numpy as np
import cv2
import threading
from loguru import logger

import rclpy

# 设置 logger level
logger.remove()
logger.add(sys.stderr, level="INFO")
from camera.camera_config import RosCameraConfig
from camera.ros_camera import RosCamera
import time
from utils.image_util import resize_pad_square

def perf_get_camera_images():
    config = RosCameraConfig(
        topic_mappings={
            "/phi/camera/head/depth/image_raw/compressedDepth": "head_depth_image",
            "/phi/camera/head/color/image_raw/compressed": "head_color_image",
            "/phi/camera/left_arm/color/image_raw/compressed": "left_arm_color_image",
            "/phi/camera/right_arm/color/image_raw/compressed": "right_arm_color_image",
            "/phi/camera/right_arm/depth/image_rect_raw/compressedDepth": "right_arm_depth_image",
            "/phi/camera/left_arm/depth/image_rect_raw/compressedDepth": "left_arm_depth_image",
        },
        fps = 15,
    )

    camera = RosCamera(config)
    camera.connect()
    camera.start()  # 启动 spin 线程，否则回调不会触发
    time.sleep(3)  # 等待接收图像
    while True:
        img_dict = camera.get_images()
       
        color_image = img_dict.get("head_color_image")
        if color_image is not None:
            logger.info(f"save head_color_image to /tmp/head_color_image.jpg")
            cv2.imwrite(f"/tmp/head_color_image.jpg", color_image)
        else:
            logger.info("no color image")
        time.sleep(1)

def test_get_single_arm_camera_images():
    config = RosCameraConfig(
        topic_mappings={
            "/phi/camera/head/depth/image_raw/compressedDepth": "head_depth_image",
            "/phi/camera/head/color/image_raw/compressed": "head_color_image",
            "/phi/camera/left_arm/color/image_raw/compressed": "left_arm_color_image",
            "/phi/camera/right_arm/color/image_raw/compressed": "right_arm_color_image",
            "/phi/camera/right_arm/depth/image_rect_raw/compressedDepth": "right_arm_depth_image",
            "/phi/camera/left_arm/depth/image_rect_raw/compressedDepth": "left_arm_depth_image",
        }
    )
    # rclpy.init()  # 必须先初始化
    camera = RosCamera(config)
    camera.connect()
    camera.start()  # 启动 spin 线程，否则回调不会触发
    time.sleep(3)  # 等待接收图像
    img_dict = camera.get_images()
    print(f"img_dict: {img_dict.keys()}")
    for name, img in img_dict.items():
        print(f"{name}: shape={img.shape}")
        logger.info(f"save {name} to /tmp/{name}.jpg")
        resized_image = resize_pad_square(img, 256)
        cv2.imwrite(f"/tmp/{name}.jpg", img)
        cv2.imwrite(f"/tmp/{name}_resized.jpg", resized_image)
    time.sleep(4)
    camera.disconnect()
    time.sleep(1)
    rclpy.shutdown()


def test_get_single_camera_images():
    config = RosCameraConfig(
        topic_mappings={
            "/phi/camera/head/left_ir/image_raw/compressed": "left_image",
            "/phi/camera/head/right_ir/image_raw/compressed": "right_image",
        }
    )
    # rclpy.init()  # 必须先初始化
    camera = RosCamera(config)
    camera.connect()
    camera.start()  # 启动 spin 线程，否则回调不会触发
    time.sleep(3)  # 等待接收图像
    img_dict = camera.get_images()
    print(f"img_dict: {img_dict.keys()}")
    for name, img in img_dict.items():
        print(f"{name}: shape={img.shape}")
        # save to local file for debug
        logger.info(f"save {name} to /tmp/{name}.jpg")
        cv2.imwrite(f"/tmp/{name}.jpg", img)
    time.sleep(4)
    camera.disconnect()
    time.sleep(1)
    rclpy.shutdown()


def test_get_multi_camera_images():
    configs = [
        RosCameraConfig(
            topic_mappings={
                "/phi/camera/head/left_ir/image_raw/compressed": "head_left_image",
                "/phi/camera/head/right_ir/image_raw/compressed": "head_right_image",
            },
            position="head",
        ),
        RosCameraConfig(
            topic_mappings={
                "/phi/camera/left_arm/color/image_raw/compressed": "left_arm_color_image",
                "/phi/camera/left_arm/depth/image_rect_raw/compressedDepth": "left_arm_depth_image",
            },
            position="left_arm",
        ),
        RosCameraConfig(
            topic_mappings={
                "/phi/camera/right_arm/color/image_raw/compressed": "right_arm_color_image",
                "/phi/camera/right_arm/depth/image_rect_raw/compressedDepth": "right_arm_depth_image",
            },
            position="right_arm",
        )
    ]
    cameras = []
    for config in configs:
        camera = RosCamera(config)
        camera.connect()
        camera.start()  # 启动 spin 线程，否则回调不会触发
        cameras.append(camera)
    
    time.sleep(300)  # 等待接收图像
    
    for camera in cameras:
        img_dict = camera.get_images()
        print(f"img_dict: {img_dict.keys()}")
        for name, img in img_dict.items():
            print(f"{name}: shape={img.shape}")
        camera.disconnect()
        time.sleep(1)
    rclpy.shutdown()


if __name__ == "__main__":
    # test_get_single_camera_images()
    # test_get_multi_camera_images()
    test_get_single_arm_camera_images()
    # perf_get_camera_images()

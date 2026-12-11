#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ROS2 图像订阅与保存示例
从 /camera/color/image_raw topic 读取图像并保存到本地文件
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CompressedImage
from cv_bridge import CvBridge
import cv2
import os
from datetime import datetime


class ImageSaver(Node):
    """图像订阅与保存节点"""
    
    def __init__(self):
        super().__init__('image_saver')
        
        # 创建 CV Bridge 用于 ROS 图像消息和 OpenCV 图像之间的转换
        self.bridge = CvBridge()
        
        # 声明参数
        camera_name_topic = "/phi/camera/head/color/image_raw/compressed"
        # camera_name_topic = "/phi/camera/right_arm/color/image_raw/compressed"
        self.declare_parameter('topic_name', camera_name_topic)
        self.declare_parameter('save_path', './saved_color_images')
        self.declare_parameter('image_format', 'jpg')  # jpg 或 png
        self.declare_parameter('save_interval', 1.0)  # 保存间隔(秒)，0表示保存所有帧
        
        # 获取参数
        self.topic_name = self.get_parameter('topic_name').value
        self.save_path = self.get_parameter('save_path').value
        self.image_format = self.get_parameter('image_format').value
        self.save_interval = self.get_parameter('save_interval').value
        
        # 创建保存目录
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)
            self.get_logger().info(f'创建保存目录: {self.save_path}')
        
        # 创建订阅者
        self.subscription = self.create_subscription(
            CompressedImage,
            self.topic_name,
            self.image_callback,
            10)
        
        self.image_count = 0
        self.last_save_time = self.get_clock().now()
        
        self.get_logger().info(f'开始订阅话题: {self.topic_name}')
        self.get_logger().info(f'图像保存路径: {self.save_path}')
        self.get_logger().info(f'保存格式: {self.image_format}')
        if self.save_interval > 0:
            self.get_logger().info(f'保存间隔: {self.save_interval} 秒')
        else:
            self.get_logger().info('保存所有接收到的帧')
    
    def image_callback(self, msg):
        """图像消息回调函数"""
        try:
            # 检查是否需要保存（基于时间间隔）
            current_time = self.get_clock().now()
            time_diff = (current_time - self.last_save_time).nanoseconds / 1e9
            
            if self.save_interval > 0 and time_diff < self.save_interval:
                return
            
            # 将 ROS CompressedImage 消息转换为 OpenCV 图像
            cv_image = self.bridge.compressed_imgmsg_to_cv2(msg, desired_encoding='bgr8')
            
            # 生成文件名（使用时间戳）
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            filename = f'image_{timestamp}.{self.image_format}'
            filepath = os.path.join(self.save_path, filename)
            
            # 保存图像
            cv2.imwrite(filepath, cv_image)
            
            self.image_count += 1
            self.last_save_time = current_time
            
            self.get_logger().info(
                f'保存第 {self.image_count} 张图像: {filename} '
                f'[{cv_image.shape[1]}x{cv_image.shape[0]}]'
            )
            
        except Exception as e:
            self.get_logger().error(f'处理图像时出错: {str(e)}')


def main(args=None):
    """主函数"""
    rclpy.init(args=args)
    
    image_saver = ImageSaver()
    
    try:
        rclpy.spin(image_saver)
    except KeyboardInterrupt:
        image_saver.get_logger().info('程序被用户中断')
    finally:
        image_saver.get_logger().info(f'总共保存了 {image_saver.image_count} 张图像')
        image_saver.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

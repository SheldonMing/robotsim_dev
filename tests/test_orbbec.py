# ******************************************************************************
#  Copyright (c) 2024 Orbbec 3D Technology, Inc
#  
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.  
#  You may obtain a copy of the License at
#  
#      http://www.apache.org/licenses/LICENSE-2.0
#  
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
# ******************************************************************************
import time
import cv2
import numpy as np
from pyorbbecsdk import *

# 全局配置参数
ESC_KEY = 27
PRINT_INTERVAL = 1  # 深度中心距离打印间隔（秒）
MIN_DEPTH = 20  # 最小有效深度（20mm）
MAX_DEPTH = 10000  # 最大有效深度（10000mm）

class TemporalFilter:
    """时间滤波器，用于平滑深度图"""
    def __init__(self, alpha):
        self.alpha = alpha
        self.previous_frame = None

    def process(self, frame):
        if self.previous_frame is None:
            result = frame
        else:
            # 加权融合当前帧和前一帧，实现平滑
            result = cv2.addWeighted(frame, self.alpha, self.previous_frame, 1 - self.alpha, 0)
        self.previous_frame = result
        return result

class OrbbecColorDepthCamera:
    """Orbbec相机封装类，同时获取彩色图和深度图"""
    def __init__(self, 
                 color_resolution=(640, 480), 
                 color_fps=30,
                 depth_alpha=0.5):
        """
        初始化相机
        :param color_resolution: 彩色图分辨率 (width, height)
        :param color_fps: 彩色图帧率
        :param depth_alpha: 深度图时间滤波权重（0~1，越大越侧重当前帧）
        """
        # 相机核心组件
        self.config = Config()
        self.pipeline = Pipeline()
        self.color_profile = None
        self.depth_profile = None
        
        # 深度图相关
        self.temporal_filter = TemporalFilter(alpha=depth_alpha)
        self.depth_scale = 1.0  # 深度缩放因子
        self.last_print_time = time.time()
        
        # 初始化彩色流和深度流
        self._init_streams(color_resolution, color_fps)
    
    def _init_streams(self, color_resolution, color_fps):
        """初始化彩色流和深度流"""
        try:
            # 1. 初始化深度流（默认配置）
            depth_profile_list = self.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
            self.depth_profile = depth_profile_list.get_default_video_stream_profile()
            assert self.depth_profile is not None, "获取默认深度流配置失败"
            self.config.enable_stream(self.depth_profile)
            print(f"✅ 深度流配置完成: {self.depth_profile}")
            
            # 2. 初始化彩色流（指定分辨率/帧率，失败则用默认）
            color_profile_list = self.pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            color_width, color_height = color_resolution
            try:
                self.color_profile = color_profile_list.get_video_stream_profile(
                    color_width, color_height, OBFormat.RGB, color_fps
                )
            except OBError as e:
                print(f"⚠️ 指定彩色流配置失败: {e}，将使用默认配置")
                self.color_profile = color_profile_list.get_default_video_stream_profile()
            assert self.color_profile is not None, "获取默认彩色流配置失败"
            self.config.enable_stream(self.color_profile)
            print(f"✅ 彩色流配置完成: {self.color_profile}")
            
            # 3. 启动相机
            self.pipeline.start(self.config)
            print("✅ 相机启动成功")
            
        except Exception as e:
            print(f"❌ 相机初始化失败: {e}")
            self.pipeline.stop()
            raise e
    
    def _frame_to_bgr_image(self, color_frame):
        """将彩色帧转换为BGR格式（适配OpenCV）"""
        if color_frame is None:
            return None
        width = color_frame.get_width()
        height = color_frame.get_height()
        data = color_frame.get_data()
        # 转换为numpy数组并调整形状
        bgr_image = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 3))
        # RGB转BGR（OpenCV默认格式）
        bgr_image = cv2.cvtColor(bgr_image, cv2.COLOR_RGB2BGR)
        return bgr_image
    
    def get_color_depth(self):
        """
        获取当前帧的彩色图和深度图
        :return: (color_image, depth_data, depth_image)
                 color_image: BGR格式彩色图（np.uint8）
                 depth_data: 原始深度数据（np.uint16，单位：mm，无效值为0）
                 depth_image: 归一化彩色映射深度图（用于可视化，np.uint8）
        """
        try:
            # 1. 等待获取帧集合
            frames = self.pipeline.wait_for_frames(100)
            if frames is None:
                return None, None, None
            
            # 2. 提取深度帧并处理
            depth_frame = frames.get_depth_frame()
            depth_data, depth_image = self._process_depth_frame(depth_frame)
            
            # 3. 提取彩色帧并处理
            color_frame = frames.get_color_frame()
            color_image = self._frame_to_bgr_image(color_frame)
            
            return color_image, depth_data, depth_image
        
        except Exception as e:
            print(f"❌ 获取帧失败: {e}")
            return None, None, None
    
    def _process_depth_frame(self, depth_frame):
        """处理深度帧，生成原始深度数据和可视化深度图"""
        if depth_frame is None:
            return None, None
        
        # 1. 验证深度格式（仅支持Y16）
        if depth_frame.get_format() != OBFormat.Y16:
            print("⚠️ 深度帧格式不是Y16，无法处理")
            return None, None
        
        # 2. 获取深度帧基本信息
        width = depth_frame.get_width()
        height = depth_frame.get_height()
        self.depth_scale = depth_frame.get_depth_scale()
        
        # 3. 转换为numpy数组并缩放
        depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
        depth_data = depth_data.reshape((height, width))
        
        # 4. 深度值过滤（保留有效范围，无效值设为0）
        depth_data_float = depth_data.astype(np.float32) * self.depth_scale
        depth_data_valid = np.where(
            (depth_data_float > MIN_DEPTH) & (depth_data_float < MAX_DEPTH),
            depth_data_float,
            0
        ).astype(np.uint16)
        
        # 5. 时间滤波平滑
        depth_data_filtered = self.temporal_filter.process(depth_data_valid)
        
        # 6. 打印中心深度距离（按间隔）
        self._print_center_depth(depth_data_filtered)
        
        # 7. 生成可视化深度图（归一化+彩色映射）
        depth_image = cv2.normalize(
            depth_data_filtered, None, 0, 255,
            cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )
        depth_image = cv2.applyColorMap(depth_image, cv2.COLORMAP_JET)
        
        return depth_data_filtered, depth_image
    
    def _print_center_depth(self, depth_data):
        """打印深度图中心位置的距离"""
        height, width = depth_data.shape
        center_y, center_x = int(height / 2), int(width / 2)
        center_distance = depth_data[center_y, center_x]
        
        current_time = time.time()
        if current_time - self.last_print_time >= PRINT_INTERVAL:
            print(f"📏 深度图中心距离: {center_distance} mm")
            self.last_print_time = current_time
    
    def stop(self):
        """停止相机并释放资源"""
        self.pipeline.stop()
        cv2.destroyAllWindows()
        print("✅ 相机已停止，资源已释放")

def frame_to_bgr_image(color_frame):
    """兼容原代码的工具函数：彩色帧转BGR图"""
    if color_frame is None:
        return None
    width = color_frame.get_width()
    height = color_frame.get_height()
    data = color_frame.get_data()
    bgr_image = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 3))
    return cv2.cvtColor(bgr_image, cv2.COLOR_RGB2BGR)

# ------------------- 测试示例 -------------------
if __name__ == "__main__":
    # 1. 初始化相机
    camera = OrbbecColorDepthCamera(
        color_resolution=(640, 480),
        color_fps=30,
        depth_alpha=0.5
    )
    
    try:
        # 2. 循环获取并显示彩色图和深度图
        while True:
            color_image, depth_data, depth_image = camera.get_color_depth()
            
            # 显示图像
            if color_image is not None:
                cv2.imshow("Color Viewer", color_image)
            if depth_image is not None:
                depth_data = depth_data / 15
                depth_data = depth_data.astype(np.uint8)
                cv2.imshow("Depth Viewer", depth_data)
            
            # 按键退出
            key = cv2.waitKey(1)
            if key == ord('q') or key == ESC_KEY:
                print("📤 收到退出指令，即将停止相机")
                break
    
    except KeyboardInterrupt:
        print("📤 收到键盘中断，即将停止相机")
    finally:
        # 3. 停止相机
        camera.stop()

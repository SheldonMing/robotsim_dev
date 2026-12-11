import time
import cv2
import numpy as np
import pyrealsense2 as rs

# 全局配置参数
ESC_KEY = 27
PRINT_INTERVAL = 1  # 深度中心距离打印间隔（秒）
MIN_DEPTH = 0.1  # 最小有效深度（0.1米，对应RealSense常规最小量程）
MAX_DEPTH = 5.0  # 最大有效深度（5.0米，对应RealSense常规最大量程）

class TemporalFilter:
    """时间滤波器，用于平滑深度图（与Orbbec类保持一致）"""
    def __init__(self, alpha):
        self.alpha = alpha
        self.previous_frame = None

    def process(self, frame):
        if self.previous_frame is None:
            result = frame
        else:
            # 加权融合当前帧和前一帧，实现噪声平滑
            result = cv2.addWeighted(frame, self.alpha, self.previous_frame, 1 - self.alpha, 0)
        self.previous_frame = result
        return result

class RealSenseColorDepthCamera:
    """Intel RealSense相机封装类，同时获取彩色图和深度图"""
    def __init__(self,
                 color_resolution=(640, 480),
                 depth_resolution=(640, 480),
                 fps=30,
                 depth_alpha=0.5,
                 align_depth_to_color=True):
        """
        初始化RealSense相机
        :param color_resolution: 彩色图分辨率 (width, height)
        :param depth_resolution: 深度图分辨率 (width, height)
        :param fps: 相机帧率（彩色/深度流保持一致）
        :param depth_alpha: 深度图时间滤波权重（0~1，越大越侧重当前帧）
        :param align_depth_to_color: 是否将深度图对齐到彩色图（消除视差偏移）
        """
        # 相机核心组件
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.align = None  # 深度-彩色对齐器
        self.depth_scale = 1.0  # 深度缩放因子（将深度值转为米）
        
        # 深度图相关
        self.temporal_filter = TemporalFilter(alpha=depth_alpha)
        self.last_print_time = time.time()
        
        # 初始化配置
        self._init_config(color_resolution, depth_resolution, fps, align_depth_to_color)
        # 启动相机并获取深度缩放因子
        self._start_pipeline()

    def _init_config(self, color_res, depth_res, fps, align_depth_to_color):
        """配置彩色流和深度流"""
        color_w, color_h = color_res
        depth_w, depth_h = depth_res

        # 1. 启用彩色流
        self.config.enable_stream(rs.stream.color, color_w, color_h, rs.format.bgr8, fps)
        print(f"✅ 彩色流配置完成: {color_w}x{color_h} @ {fps}fps (BGR8格式)")

        # 2. 启用深度流
        self.config.enable_stream(rs.stream.depth, depth_w, depth_h, rs.format.z16, fps)
        print(f"✅ 深度流配置完成: {depth_w}x{depth_h} @ {fps}fps (Z16格式)")

        # 3. 初始化深度-彩色对齐器（若开启对齐）
        if align_depth_to_color:
            self.align = rs.align(rs.stream.color)
            print("✅ 已启用深度图对齐到彩色图")

    def _start_pipeline(self):
        """启动相机流水线并获取关键参数"""
        try:
            # 启动相机
            profile = self.pipeline.start(self.config)
            print("✅ RealSense相机启动成功")

            # 2. 获取深度缩放因子（将z16格式的深度值转为米）
            depth_sensor = profile.get_device().first_depth_sensor()
            self.depth_scale = depth_sensor.get_depth_scale()
            print(f"✅ 深度缩放因子获取成功: {self.depth_scale}（1单位深度值 = {self.depth_scale} 米）")

        except Exception as e:
            print(f"❌ 相机启动失败: {e}")
            self.pipeline.stop()
            raise e

    def _process_frames(self):
        """获取并处理原始帧，返回对齐后的彩色帧和深度帧"""
        # 等待获取帧集合
        frames = self.pipeline.wait_for_frames()
        if frames is None:
            return None, None

        # 深度图对齐到彩色图（若开启）
        if self.align is not None:
            frames = self.align.process(frames)

        # 提取彩色帧和深度帧
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        # 验证帧有效性
        if not color_frame or not depth_frame:
            return None, None

        return color_frame, depth_frame

    def get_color_depth(self):
        """
        获取当前帧的彩色图和深度图
        :return: (color_image, depth_data, depth_image)
                 color_image: BGR格式彩色图（np.uint8，可直接用cv2显示）
                 depth_data: 原始深度数据（np.uint16，单位：米，无效值为0）
                 depth_image: 归一化彩色映射深度图（用于可视化，np.uint8）
        """
        try:
            # 1. 获取对齐后的帧
            color_frame, depth_frame = self._process_frames()
            if color_frame is None or depth_frame is None:
                return None, None, None

            # 2. 转换彩色帧为numpy数组（直接为BGR格式，无需转换）
            color_image = np.asanyarray(color_frame.get_data())

            # 3. 处理深度帧
            depth_data, depth_image = self._process_depth_frame(depth_frame)

            return color_image, depth_data, depth_image

        except Exception as e:
            print(f"❌ 获取/处理帧失败: {e}")
            return None, None, None

    def _process_depth_frame(self, depth_frame):
        """处理深度帧，生成原始深度数据和可视化深度图"""
        # 1. 转换深度帧为numpy数组（z16格式，原始值）
        depth_data_raw = np.asanyarray(depth_frame.get_data(), dtype=np.uint16)

        # 2. 转换为米单位并过滤有效范围
        depth_data_meters = depth_data_raw.astype(np.float32) * self.depth_scale
        # 保留有效深度值，无效值设为0
        depth_data_valid = np.where(
            (depth_data_meters >= MIN_DEPTH) & (depth_data_meters <= MAX_DEPTH),
            depth_data_meters,
            0.0
        ).astype(np.float32)

        # 3. 转换回uint16格式（便于时间滤波和后续处理，单位：原始深度值）
        depth_data_uint16 = np.where(
            depth_data_valid > 0,
            (depth_data_valid / self.depth_scale).astype(np.uint16),
            0
        )

        # 4. 时间滤波平滑深度图
        depth_data_filtered = self.temporal_filter.process(depth_data_uint16)

        # 5. 打印中心深度距离（按间隔）
        self._print_center_depth(depth_data_filtered)

        # 6. 生成可视化深度图（归一化+彩色映射）
        depth_image = cv2.normalize(
            depth_data_filtered, None, 0, 255,
            cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )
        depth_image = cv2.applyColorMap(depth_image, cv2.COLORMAP_JET)

        # 7. 转换滤波后的深度数据为米单位，返回给用户
        depth_data_final = depth_data_filtered.astype(np.float32) * self.depth_scale
        depth_data_final[depth_data_filtered == 0] = 0.0

        return depth_data_final, depth_image

    def _print_center_depth(self, depth_data_uint16):
        """打印深度图中心位置的距离（单位：米）"""
        height, width = depth_data_uint16.shape
        center_y, center_x = int(height / 2), int(width / 2)
        center_depth_uint16 = depth_data_uint16[center_y, center_x]

        # 转换为米单位并打印
        if center_depth_uint16 > 0:
            center_distance_m = center_depth_uint16 * self.depth_scale
        else:
            center_distance_m = 0.0

        current_time = time.time()
        if current_time - self.last_print_time >= PRINT_INTERVAL:
            print(f"📏 深度图中心距离: {center_distance_m:.3f} 米")
            self.last_print_time = current_time

    def stop(self):
        """停止相机并释放资源"""
        self.pipeline.stop()
        cv2.destroyAllWindows()
        print("✅ RealSense相机已停止，资源已释放")

# ------------------- 测试示例 -------------------
if __name__ == "__main__":
    # 1. 初始化RealSense相机
    try:
        camera = RealSenseColorDepthCamera(
            color_resolution=(640, 480),
            depth_resolution=(640, 480),
            fps=30,
            depth_alpha=0.5,
            align_depth_to_color=True
        )
    except Exception as e:
        print(f"❌ 相机初始化失败，程序退出: {e}")
        exit(1)

    try:
        # 2. 循环获取并显示彩色图和深度图
        while True:
            color_image, depth_data, depth_image = camera.get_color_depth()

            # 显示图像
            if color_image is not None:
                cv2.imshow("RealSense Color Viewer", color_image)
            if depth_image is not None:
                cv2.imshow("RealSense Depth Viewer", depth_image)

            # 按键退出（q或ESC）
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ESC_KEY:
                print("📤 收到退出指令，即将停止相机")
                break

    except KeyboardInterrupt:
        print("📤 收到键盘中断，即将停止相机")
    finally:
        # 3. 安全停止相机
        camera.stop()

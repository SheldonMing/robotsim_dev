# ******************************************************************************
# Orbbec 相机推流 + 非阻塞接收示例
# ******************************************************************************
import time
import cv2
import numpy as np
import zmq
import multiprocessing as mp
from pyorbbecsdk import *

ESC_KEY = 27
JPEG_QUALITY = 80
SEND_FPS = 30
BIND_ADDR = "tcp://*:8051"
CONNECT_ADDR = "tcp://127.0.0.1:8051"
TARGET_SIZE = 256  # 输出正方形尺寸
PRINT_INTERVAL = 30
ESC_KEY = 27
PRINT_INTERVAL = 1  # 深度中心距离打印间隔（秒）
MIN_DEPTH = 20  # 最小有效深度（20mm）
MAX_DEPTH = 10000  # 最大有效深度（10000mm）

# -------------------- 图像填充 + resize --------------------
def resize_and_pad_square(img, target_size=256, pad_color=(0,0,0)):
    """将图像填充为正方形并resize到 target_size"""
    if img is None or len(img.shape) < 2:
        return None
    h, w = img.shape[:2]
    size = max(h, w)
    top = (size - h) // 2
    bottom = size - h - top
    left = (size - w) // 2
    right = size - w - left
    padded = cv2.copyMakeBorder(img, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=pad_color)
    resized = cv2.resize(padded, (target_size, target_size),
                         interpolation=cv2.INTER_LINEAR)
    return resized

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


# -------------------- 推流进程 --------------------
def orbbec_send_loop(bind_addr=BIND_ADDR, send_fps=SEND_FPS, target_size=TARGET_SIZE):
    camera = OrbbecColorDepthCamera()
    ctx = zmq.Context()
    socket = ctx.socket(zmq.PUB)
    socket.bind(bind_addr)
    interval = 1.0 / send_fps
    last_time = time.time()

    while True:
        if time.time() - last_time < interval:
            time.sleep(0.001)
            continue
        last_time = time.time()

        color_img, _, depth_img = camera.get_color_depth()
        if color_img is None or depth_img is None:
            continue

        # 填充正方形 + resize
        color_img = resize_and_pad_square(color_img, target_size)
        depth_img = resize_and_pad_square(depth_img, target_size)

        # JPEG编码
        ok1, color_jpg = cv2.imencode('.jpg', color_img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        ok2, depth_jpg = cv2.imencode('.jpg', depth_img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok1 and ok2:
            socket.send_multipart([b"color_depth_pair", color_jpg.tobytes(), depth_jpg.tobytes()])

# 启动进程函数
def start_orbbec_service():
    p = mp.Process(target=orbbec_send_loop, daemon=True)
    p.start()
    return p

# -------------------- 非阻塞订阅器 --------------------
class OrbbecSubscriber:
    def __init__(self, connect_addr=CONNECT_ADDR):
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.connect(connect_addr)
        self.sock.setsockopt(zmq.SUBSCRIBE, b"color_depth_pair")
        self.last_color = None
        self.last_depth = None

    def get_latest(self):
        """非阻塞获取最新帧，如果没新帧返回上一帧"""
        import zmq
        try:
            parts = self.sock.recv_multipart(flags=zmq.NOBLOCK)
            if len(parts) != 3:
                return self.last_color, self.last_depth
            _, color_data, depth_data = parts
            color_img = cv2.imdecode(np.frombuffer(color_data, np.uint8), cv2.IMREAD_COLOR)
            depth_img = cv2.imdecode(np.frombuffer(depth_data, np.uint8), cv2.IMREAD_COLOR)
            self.last_color = color_img
            self.last_depth = depth_img
        except zmq.Again:
            pass
        return self.last_color, self.last_depth

# -------------------- 测试示例 --------------------
if __name__ == "__main__":
    # 启动 Orbbec 推流
    stream_process = start_orbbec_service()
    time.sleep(2)  # 等待初始化

    sub = OrbbecSubscriber()

    while True:
        start = time.time()
        color, depth = sub.get_latest()
        end = time.time()
        print(end - start)
        if color is not None:
            cv2.imshow("Color", color)
        if depth is not None:
            cv2.imshow("Depth", depth)
        key = cv2.waitKey(1) & 0xFF
        if key == ESC_KEY:
            break

    cv2.destroyAllWindows()
    stream_process.terminate()
    stream_process.join(timeout=5)
    print("✅ 退出完成")

from loguru import logger
import os
import abc
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from camera.camera_config import CameraConfig, RosCameraConfig
from camera.camera import Camera
import cv2
import numpy as np
from typing import ClassVar

# TurboJPEG 可选，用于高性能解码
try:
    from turbojpeg import TurboJPEG, TJPF_BGR
    _turbojpeg: TurboJPEG | None = None
    _turbojpeg_lock = threading.Lock()
    _TURBOJPEG_AVAILABLE = True
except ImportError:
    _TURBOJPEG_AVAILABLE = False
    logger.info("TurboJPEG not available, falling back to cv2.imdecode")


def _get_turbojpeg() -> 'TurboJPEG | None':
    """懒加载 TurboJPEG 实例（线程安全）"""
    global _turbojpeg
    if not _TURBOJPEG_AVAILABLE:
        return None
    with _turbojpeg_lock:
        if _turbojpeg is None:
            try:
                _turbojpeg = TurboJPEG()
                logger.info("TurboJPEG initialized for fast JPEG decoding")
            except Exception as e:
                logger.warning(f"Failed to init TurboJPEG: {e}, fallback to cv2")
                return None
        return _turbojpeg


# ROS2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import CompressedImage


# 全局线程池，用于并行解码图像
_decode_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()
_executor_ref_count = 0


def _get_decode_executor(max_workers: int = 4) -> ThreadPoolExecutor:
    """获取共享的解码线程池"""
    global _decode_executor, _executor_ref_count
    with _executor_lock:
        if _decode_executor is None:
            _decode_executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="img_decode")
            logger.info(f"Created image decode thread pool with {max_workers} workers")
        _executor_ref_count += 1
        return _decode_executor


def _release_decode_executor():
    """释放解码线程池引用"""
    global _decode_executor, _executor_ref_count
    with _executor_lock:
        _executor_ref_count -= 1
        if _executor_ref_count <= 0 and _decode_executor is not None:
            _decode_executor.shutdown(wait=False)
            _decode_executor = None
            _executor_ref_count = 0
            logger.info("Shutdown image decode thread pool")


class _SharedRosNode(Node):
    """共享的 ROS 节点，管理所有相机的订阅"""
    _instance: ClassVar['_SharedRosNode | None'] = None
    _lock: ClassVar[threading.RLock] = threading.RLock()  # 使用可重入锁
    _ref_count: ClassVar[int] = 0
    _spin_thread: ClassVar[threading.Thread | None] = None
    _running: ClassVar[bool] = False
    
    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        # 确保 rclpy 已初始化
        if not rclpy.ok():
            rclpy.init()
        super().__init__('ros_camera_shared_node')
        self._initialized = True
        self._subscriptions_map: dict[str, any] = {}  # topic -> subscription
        logger.info("Created shared ROS camera node")
    
    @classmethod
    def acquire(cls) -> '_SharedRosNode':
        """获取共享节点实例，增加引用计数"""
        with cls._lock:
            cls._ref_count += 1
            instance = cls()
            logger.debug(f"Acquired shared node, ref_count={cls._ref_count}")
            return instance
    
    @classmethod
    def release(cls):
        """释放共享节点，减少引用计数"""
        with cls._lock:
            cls._ref_count -= 1
            logger.debug(f"Released shared node, ref_count={cls._ref_count}")
            if cls._ref_count <= 0:
                cls._stop_spin()
                if cls._instance is not None:
                    cls._instance.destroy_node()
                    cls._instance = None
                cls._ref_count = 0
                logger.info("Destroyed shared ROS camera node")
    
    @classmethod
    def start_spin(cls):
        """启动共享的 spin 线程"""
        with cls._lock:
            if cls._spin_thread is not None and cls._spin_thread.is_alive():
                return
            if cls._instance is None:
                return
            
            cls._running = True
            cls._spin_thread = threading.Thread(target=cls._spin_loop, daemon=True)
            cls._spin_thread.start()
            logger.info("Started shared ROS spin thread")
    
    @classmethod
    def _spin_loop(cls):
        """后台线程循环处理 ROS 消息"""
        while cls._running and cls._instance is not None:
            rclpy.spin_once(cls._instance, timeout_sec=0.01)
    
    @classmethod
    def _stop_spin(cls):
        """停止 spin 线程"""
        cls._running = False
        if cls._spin_thread is not None:
            cls._spin_thread.join(timeout=1.0)
            cls._spin_thread = None
            logger.info("Stopped shared ROS spin thread")


class RosCamera(Camera):
    """从 ROS topic 获取压缩图像的相机类
    
    多个 RosCamera 实例共享同一个 ROS 节点和解码线程池，避免性能问题
    """
    def __init__(self, config: RosCameraConfig, decode_workers: int = 4) -> None:
        """
        Args:
            config: 相机配置
            decode_workers: 解码线程池大小，默认4
        """
        super().__init__(config)
        
        self.config: RosCameraConfig = config
        self._images: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self._subscriptions: list = []
        self._node: _SharedRosNode | None = None
        self._decode_workers = decode_workers
        self._executor: ThreadPoolExecutor | None = None
        
        # FPS 限制相关
        self._target_fps = config.fps  # 目标 FPS，None 表示不限制
        self._min_interval = 1.0 / self._target_fps if self._target_fps else 0.0
        self._last_process_time: dict[str, float] = {}  # 每个 obs_name 上次处理时间
        
        # QoS 配置：最新消息优先，队列深度为1
        self._qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            durability=DurabilityPolicy.VOLATILE
        )
        
        if self._target_fps:
            logger.info(f"RosCamera FPS limit enabled: {self._target_fps} fps (min_interval={self._min_interval*1000:.1f}ms)")

    def connect(self) -> None:
        """创建订阅者，订阅配置中的所有 topic"""
        if self.config.topic_mappings is None:
            logger.warning("No topic mappings configured")
            return
        
        # 获取共享节点和解码线程池
        self._node = _SharedRosNode.acquire()
        self._executor = _get_decode_executor(self._decode_workers)
        
        for topic_name, obs_name in self.config.topic_mappings.items():
            # 使用闭包捕获 obs_name
            def create_callback(name: str):
                print(f"Creating callback for {name}")
                def callback(msg: CompressedImage):
                    self._image_callback(msg, name)
                return callback
            
            sub = self._node.create_subscription(
                CompressedImage,
                topic_name,
                create_callback(obs_name),
                self._qos_profile
            )
            self._subscriptions.append(sub)
            logger.info(f"Subscribed to topic: {topic_name} -> {obs_name}")
    
    def _image_callback(self, msg: CompressedImage, obs_name: str) -> None:
        """处理接收到的压缩图像消息，提交到线程池解码"""
        recv_time = time.time()
        
        # FPS 限制检查：如果距离上次处理时间不足，跳过本次消息
        if self._target_fps:
            last_time = self._last_process_time.get(obs_name, 0.0)
            elapsed = recv_time - last_time
            if elapsed < self._min_interval:
                logger.trace(f"[{obs_name}] 跳过消息: elapsed={elapsed*1000:.1f}ms < min_interval={self._min_interval*1000:.1f}ms")
                return
            self._last_process_time[obs_name] = recv_time
            
        # 获取消息时间戳
        msg_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        latency_ms = (recv_time - msg_stamp) * 1000 if msg_stamp > 0 else 0
            
        logger.debug(f"[{obs_name}] 收到图像: msg_stamp={msg_stamp:.3f}, "
                     f"延迟={latency_ms:.1f}ms, size={len(msg.data)} bytes")
            
        if self._executor is not None:
            # 复制数据，避免消息被回收
            data = bytes(msg.data)
            format = msg.format
            self._executor.submit(self._decode_image, data, obs_name, format, recv_time)
        else:
            logger.warning("No decode executor available")
        
    def _decode_image(self, data: bytes, obs_name: str, format: str, recv_time: float) -> None:
        """在线程池中解码图像
        
        优化：
        1. 优先使用 TurboJPEG（比 cv2.imdecode 快 2-3 倍）
        2. 深度图保留原始 16-bit 数据，可视化在需要时再做
        """
        decode_start = time.time()
        try:
            # 处理深度图
            if 'compressedDepth' in format:
                arr = np.frombuffer(data, dtype=np.uint8)
                # compressedDepth 前12字节是 header，需要跳过
                if len(arr) <= 12:
                    logger.warning(f"深度图数据太短: {len(arr)} bytes")
                    return
                arr = arr[12:]  # 跳过 header
                image = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)  # 16-bit 单通道
                # 注意：保留原始深度数据，不做可视化转换
                # 如需可视化可调用 visualize_depth()
            else:
                # 优先使用 TurboJPEG 解码 JPEG
                image = None
                if 'jpeg' in format.lower() or 'jpg' in format.lower():
                    tj = _get_turbojpeg()
                    if tj is not None:
                        try:
                            image = tj.decode(data, pixel_format=TJPF_BGR)
                        except Exception as e:
                            logger.debug(f"TurboJPEG decode failed: {e}, fallback to cv2")
                
                # 回退到 OpenCV 解码
                if image is None:
                    np_arr = np.frombuffer(data, np.uint8)
                    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            
            decode_time_ms = (time.time() - decode_start) * 1000
            total_time_ms = (time.time() - recv_time) * 1000
                
            if image is not None:
                with self._lock:
                    self._images[obs_name] = image
                logger.debug(f"[{obs_name}] 解码完成: shape={image.shape}, "
                             f"解码耗时={decode_time_ms:.1f}ms, 总耗时={total_time_ms:.1f}ms")
            else:
                logger.warning(f"Failed to decode image for {obs_name}")
        except Exception as e:
            logger.error(f"Error processing image for {obs_name}: {e}")
    
    @staticmethod
    def visualize_depth(depth_image: np.ndarray) -> np.ndarray:
        """将 16-bit 深度图转为彩色可视化图像
        
        Args:
            depth_image: 16-bit 单通道深度图
        Returns:
            BGR 彩色图像
        """
        depth_normalized = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX)
        return cv2.applyColorMap(depth_normalized.astype(np.uint8), cv2.COLORMAP_JET)
    
    def start(self) -> None:
        """启动后台线程持续处理 ROS 消息"""
        _SharedRosNode.start_spin()
    
    def stop(self) -> None:
        """停止后台线程（会影响所有使用共享节点的相机）"""
        # 注意：不单独停止，由 disconnect 统一管理
        pass

    def disconnect(self) -> None:
        """清理订阅者并释放共享资源"""
        if self._node is not None:
            for sub in self._subscriptions:
                self._node.destroy_subscription(sub)
            self._subscriptions.clear()
            _SharedRosNode.release()
            self._node = None
        
        if self._executor is not None:
            _release_decode_executor()
            self._executor = None
        
        logger.info("Disconnected camera subscriptions")

    def get_images(self) -> dict[str, np.ndarray]:
        """返回内存中存储的所有图像
        
        Returns:
            dict: 键为 obs_name，值为 numpy 图像数组
        """
        with self._lock:
            # 返回图像的浅拷贝，避免外部修改
            return dict(self._images)
    
    def spin_once(self, timeout_sec: float = 0.01) -> None:
        """处理一次 ROS 消息"""
        if self._node is not None:
            rclpy.spin_once(self._node, timeout_sec=timeout_sec)
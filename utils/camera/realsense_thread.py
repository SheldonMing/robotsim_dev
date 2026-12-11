import time
import cv2
import numpy as np
import pyrealsense2 as rs
import threading
import logging
from typing import Dict, Optional
logger = logging.getLogger(__name__)

# --------------------- 配置 ---------------------
SEND_FPS = 30
BASE_ZMQ_PORT = 4081  # 基础端口，每个相机依次使用 4081, 4082, 4083...
TARGET_SIZE = 256
JPEG_QUALITY = 80

# --------------------- 工具函数 ---------------------
def resize_pad_square(img, size=256, pad_color=(0, 0, 0)):
    """
    将图像填充为正方形后 resize
    """
    if img is None:
        return None
    h, w = img.shape[:2]
    max_side = max(h, w)
    pad_top = (max_side - h) // 2
    pad_bottom = max_side - h - pad_top
    pad_left = (max_side - w) // 2
    pad_right = max_side - w - pad_left
    padded = cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right,
                                cv2.BORDER_CONSTANT, value=pad_color)
    resized = cv2.resize(padded, (size, size), interpolation=cv2.INTER_LINEAR)
    return resized

class RealsenseCamera:
    """RealSense 相机采集器，使用独立线程持续采集图像帧"""

    def __init__(self, camera_serial: str, port: int, fps=SEND_FPS, resize_flag=True):
        self.camera_serial = camera_serial
        self.port = port
        self.fps = fps
        self.resize_flag = resize_flag
        self.run_flag = False
        self.frame_lock = threading.Lock()
        self.latest_frame_color: Optional[np.ndarray] = None
        self.latest_frame_depth: Optional[np.ndarray] = None
        self._thread: Optional[threading.Thread] = None
        self._pipeline: Optional[rs.pipeline] = None

    def start(self):
        """启动采集线程（非阻塞，立即返回）"""
        if self.run_flag:
            logger.warning(f"相机 {self.camera_serial} 已在运行，无需重复启动")
            return
        self.run_flag = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info(f"相机 {self.camera_serial} 采集线程已启动")

    def _capture_loop(self):
        """采集循环（在独立线程中运行）"""
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(self.camera_serial)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

        try:
            pipeline.start(config)
            self._pipeline = pipeline
            logger.info(f"相机 {self.camera_serial} 启动成功")

            interval = 1.0 / self.fps
            last_time = time.time()

            while self.run_flag:
                if time.time() - last_time < interval:
                    time.sleep(0.001)
                    continue
                last_time = time.time()

                # 获取帧
                frames = pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    logger.warning(f"相机 {self.camera_serial} 获取帧失败")
                    continue

                # 转成 numpy
                color_img = np.asanyarray(color_frame.get_data())
                depth_img = np.asanyarray(depth_frame.get_data())
                depth_img = cv2.convertScaleAbs(depth_img, alpha=0.03)

                # 填充为正方形 + resize
                if self.resize_flag:
                    color_img_sq = resize_pad_square(color_img, TARGET_SIZE)
                    depth_img_sq = resize_pad_square(depth_img, TARGET_SIZE)
                else:
                    color_img_sq = color_img
                    depth_img_sq = depth_img

                with self.frame_lock:
                    self.latest_frame_color = color_img_sq
                    self.latest_frame_depth = depth_img_sq

        except Exception as e:
            logger.error(f"相机 {self.camera_serial} 采集异常: {e}")
        finally:
            pipeline.stop()
            logger.info(f"相机 {self.camera_serial} pipeline 已停止")

    def stop(self):
        """停止采集线程并等待退出"""
        if not self.run_flag:
            return
        logger.info(f"相机 {self.camera_serial} 正在停止...")
        self.run_flag = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        logger.info(f"相机 {self.camera_serial} 已停止")

    def get_latest(self):
        """获取最新一帧图像（线程安全）"""
        with self.frame_lock:
            return self.latest_frame_color, self.latest_frame_depth


class MultiRealsenseCamera:
    """多相机管理器，为每个相机创建独立的 RealsenseCamera 采集线程"""

    def __init__(self, serial_port_map: Dict[str, int], fps: int = SEND_FPS, resize_flag: bool = True):
        """
        :param serial_port_map: 相机序列号到端口的映射字典，如 {"12345": 4081, "67890": 4082}
        :param fps: 采集帧率
        :param resize_flag: 是否 resize 为正方形
        """
        self.cameras: Dict[str, RealsenseCamera] = {}
        for serial, port in serial_port_map.items():
            cam = RealsenseCamera(serial, port, fps=fps, resize_flag=resize_flag)
            self.cameras[serial] = cam
        logger.info(f"MultiRealsenseCamera 初始化完成，共 {len(self.cameras)} 个相机")

    def start(self):
        """启动所有相机的采集线程"""
        for serial, cam in self.cameras.items():
            cam.start()
        logger.info("所有相机采集线程已启动")

    def get_latest(self, camera_serial: Optional[str] = None):
        """
        获取指定/所有相机的最新帧（线程安全）
        :param camera_serial: 指定相机序列号，返回该相机帧；None 返回所有相机帧
        :return: 指定相机的 (color, depth) 或 所有相机的字典 {serial: (color, depth)}
        """
        if camera_serial:
            cam = self.cameras.get(camera_serial)
            if cam is None:
                logger.warning(f"未找到相机 {camera_serial}")
                return (None, None)
            return cam.get_latest()

        result: Dict[str, tuple] = {}
        for serial, cam in self.cameras.items():
            result[serial] = cam.get_latest()
        return result

    def stop(self):
        """停止所有相机采集线程"""
        for serial, cam in self.cameras.items():
            cam.stop()
        logger.info("所有相机已停止")

def list_realsense_devices() -> list[str]:
    """列出所有已连接的RealSense相机序列号"""
    ctx = rs.context()
    devices = ctx.query_devices()
    serials = [dev.get_info(rs.camera_info.serial_number) for dev in devices]
    logger.info(f"检测到 {len(serials)} 个RealSense相机: {serials}")
    return serials

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # 1. 列出所有可用的RealSense相机
    camera_serials = list_realsense_devices()
    if not camera_serials:
        logger.error("未检测到RealSense相机！")
        exit(1)

    # 2. 为每个相机分配独立端口并创建映射关系
    serial_port_map = {}
    for idx, serial in enumerate(camera_serials):
        port = BASE_ZMQ_PORT + idx
        serial_port_map[serial] = port

    # 3. 创建多相机管理器并启动采集
    multi_cam = MultiRealsenseCamera(serial_port_map)
    multi_cam.start()

    # 等待相机启动
    time.sleep(1)

    # 4. 循环获取并显示所有相机的画面
    try:
        while True:
            start = time.time()
            all_frames = multi_cam.get_latest()
            end = time.time()
            logger.info(f"获取所有相机帧耗时: {(end - start)*1000}ms")
            for serial, (color, depth) in all_frames.items():
                logger.info(f"相机 {serial} 获取帧: {color.shape}, {depth.shape}")
                # if color is not None:
                #     cv2.imshow(f"Color - {serial}", color)
                # if depth is not None:
                #     cv2.imshow(f"Depth - {serial}", depth)

            # key = cv2.waitKey(1) & 0xFF
            # if key == 27:  # ESC 退出
                # break
    finally:
        multi_cam.stop()
        cv2.destroyAllWindows()
        logger.info("程序已退出")
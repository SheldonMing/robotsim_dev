import cv2
import zmq
import numpy as np
import time
from loguru import logger

# ROS2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import CompressedImage


# ---- Topic ----
# COLOR_TOPIC = "/phi/head/color/image_raw/compressed"
COLOR_TOPIC = "/phi/camera/head/depth/image_raw/compressedDepth"
# COLOR_TOPIC = "/phi/camera/left_arm/image_raw/compressed"

# ---- 图像参数 ----
TARGET_W = 1280
TARGET_H = 720
JPEG_QUALITY = 70

# ---- 发送帧率控制 ----
SEND_FPS = 10
SEND_INTERVAL = 1.0 / SEND_FPS


def init_socket_xr():
    """初始化ZMQ PUB socket"""
    context = zmq.Context()
    socket_xr = context.socket(zmq.PUB)
    
    # 设置发送缓冲区大小（避免阻塞）
    socket_xr.setsockopt(zmq.SNDHWM, 1)  # 发送队列高水位线设为1，只保留最新帧
    socket_xr.setsockopt(zmq.LINGER, 0)  # 关闭时立即丢弃未发送数据
    
    socket_xr.bind("tcp://*:5301")
    return socket_xr


def decode_compressed(msg: CompressedImage) -> np.ndarray | None:
    """将 CompressedImage 消息解码为 numpy 数组"""
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    
    # 检查是否是 compressedDepth 格式
    if 'compressedDepth' in msg.format:
        # compressedDepth 前12字节是 header，需要跳过
        if len(arr) <= 12:
            logger.warning(f"深度图数据太短: {len(arr)} bytes")
            return None
        arr = arr[12:]  # 跳过 header
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)  # 16-bit 单通道
        if img is not None:
            # 将深度图转为可视化的 BGR 图像
            # 归一化到 0-255
            depth_normalized = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
            img = cv2.applyColorMap(depth_normalized.astype(np.uint8), cv2.COLORMAP_JET)
    else:
        # 普通 compressed 格式
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    
    return img


def process_and_send(img: np.ndarray, socket_xr: zmq.Socket):
    """处理图像并通过ZMQ发送"""
    # 缩放到目标尺寸
    resized = cv2.resize(img, (TARGET_W, TARGET_H))
    
    # 添加 alpha 通道
    alpha_channel = np.ones((TARGET_H, TARGET_W), dtype=np.uint8) * 255
    img_with_alpha = np.dstack((resized, alpha_channel))  # (H, W, 4)
    
    # JPEG 编码
    _, buf = cv2.imencode('.jpg', img_with_alpha,
                          [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    
    socket_xr.send(buf.tobytes(), zmq.NOBLOCK)


class ColorImageNode(Node):
    def __init__(self, socket_xr: zmq.Socket):
        super().__init__("xr_color_image_node")
        self.socket_xr = socket_xr
        self._last_send_time = 0.0

        # 配置 QoS：只保留最新1帧，处理不过来直接丢弃旧数据
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.VOLATILE,
        )

        # 订阅彩色图像topic
        self.color_sub = self.create_subscription(
            CompressedImage,
            COLOR_TOPIC,
            self.color_callback,
            qos
        )
        logger.info(f"ColorImageNode 已启动，订阅 {COLOR_TOPIC}")

    def color_callback(self, msg: CompressedImage):
        # 采样控制：未到发送间隔直接丢弃
        print(f'_______')
        now = time.time()
        if now - self._last_send_time < SEND_INTERVAL:
            return
        self._last_send_time = now

        img = decode_compressed(msg)
        if img is None:
            logger.warning("图像解码失败，跳过本帧")
            return

        try:
            process_and_send(img, self.socket_xr)
            logger.info("已发送彩色图像")
        except Exception as e:
            logger.error(f"发送失败: {e}")


def main():
    rclpy.init()
    socket_xr = init_socket_xr()
    logger.info("ZMQ PUB socket 已绑定 tcp://*:5301")

    node = ColorImageNode(socket_xr)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        logger.info("收到中断信号，退出")
    finally:
        node.destroy_node()
        rclpy.shutdown()
        socket_xr.close()


if __name__ == "__main__":
    main()

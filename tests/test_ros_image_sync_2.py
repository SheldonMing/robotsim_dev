from tqdm import tqdm
import cv2
import zmq
import numpy as np
import threading
import queue
import time
from loguru import logger

# ROS2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import CompressedImage
from message_filters import ApproximateTimeSynchronizer, Subscriber


import struct
import zmq
import numpy as np


# 与 C++ 侧约定的 magic 字节
_MAGIC = bytes([0xBE, 0xEF])

# OpenCV type 映射（channels -> cv_type）
_CV_TYPE = {1: 0, 2: 8, 3: 16, 4: 24}


def _build_raw_frame(img: np.ndarray) -> bytes:
    """
    将 numpy 图像打包为原始帧协议二进制数据。

    参数
    ----
    img : np.ndarray
        OpenCV 图像，dtype=uint8，支持 1/2/3/4 通道。
        通道顺序须与接收侧约定一致，通常为 BGR（cv2.imread 默认）。

    返回
    ----
    bytes
        协议消息体（header + 像素数据），可直接传入 socket.send()。
    """
    rows, cols = img.shape[:2]
    channels = img.shape[2] if img.ndim == 3 else 1
    cv_type = _CV_TYPE.get(channels, 16)

    # header: magic(2B) + rows(4B) + cols(4B) + cv_type(4B) = 14B
    header = _MAGIC + struct.pack("<iii", rows, cols, cv_type)
    return header + img.tobytes()


# ---- Topics ----
LEFT_TOPIC  = "/phi/camera/head/left_ir/image_raw/compressed"
RIGHT_TOPIC = "/phi/camera/head/right_ir/image_raw/compressed"

# ---- 图像拼接参数 ----
TARGET_W    = 1280   # 单张缩放宽度
TARGET_H    = 720    # 单张缩放高度
JPEG_QUALITY = 70


def init_socket_xr():
    context = zmq.Context()
    socket_xr = context.socket(zmq.PUB)
    
    # 设置发送缓冲区大小（避免阻塞）
    socket_xr.setsockopt(zmq.SNDHWM, 1)  # 发送队列高水位线设为1，只保留最新帧
    socket_xr.setsockopt(zmq.LINGER, 0)  # 关闭时立即丢弃未发送数据
    
    socket_xr.bind("tcp://*:5302")
    return socket_xr


def decode_compressed(msg: CompressedImage) -> np.ndarray | None:
    """将 CompressedImage 消息解码为 BGR numpy 数组"""
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def stitch_and_send_v1(left_img: np.ndarray, right_img: np.ndarray, socket_xr: zmq.Socket):
    left_frame = cv2.resize(left_img, (1280, 720))
    right_frame = cv2.resize(right_img, (1280, 720))
    # left_frame =  np.ones((720, 1280, 3), dtype=np.uint8) * 255
    # right_frame = np.zeros((720, 1280, 3), dtype=np.uint8) * 255

    alpha_channel = np.ones((720, 2560), dtype=np.uint8) * 255
    draw_pic = np.ones((720, 2560, 3), dtype=np.uint8) * 255
    draw_pic[0:720, 0:1280] = left_frame
    draw_pic[:, 1280:] = right_frame
    img_with_alpha = np.dstack((draw_pic, alpha_channel))  # RGB+Alpha (H,W,4)

    # 在线程中进行图像编码
    _, buf = cv2.imencode('.jpg', img_with_alpha, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    # 保存到本地
    cv2.imwrite('/tmp/stitched_image.jpg', img_with_alpha)
    socket_xr.send(buf.tobytes())

def stitch_and_send(left_img: np.ndarray, right_img: np.ndarray, socket_xr: zmq.Socket):
    """将左右图拼接为一张宽图（带 alpha 通道）并通过 ZMQ 发送"""
    left_resized  = cv2.resize(left_img,  (TARGET_W, TARGET_H))
    right_resized = cv2.resize(right_img, (TARGET_W, TARGET_H))

    # 左右横向拼接
    canvas = np.ones((TARGET_H, TARGET_W * 2, 3), dtype=np.uint8) * 255
    canvas[0:TARGET_H, 0:TARGET_W]           = left_resized
    canvas[0:TARGET_H, TARGET_W:TARGET_W*2]  = right_resized

    # 添加 alpha 通道
    alpha_channel = np.ones((TARGET_H, TARGET_W * 2), dtype=np.uint8) * 255
    img_with_alpha = np.dstack((canvas, alpha_channel))  # (H, W, 4)

    _, buf = cv2.imencode('.jpg', img_with_alpha,
                          [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    
    # payload = _build_raw_frame(img_with_alpha)
    # 保存到本地
    # cv2.imwrite('/tmp/stitched_image.jpg', img_with_alpha)
    socket_xr.send(buf.tobytes(), zmq.NOBLOCK)
    # socket_xr.send(payload, zmq.NOBLOCK)


SEND_FPS     = 10                    # 目标发送帧率
SEND_INTERVAL = 1.0 / SEND_FPS      # 发送间隔（秒）


class ImageSyncNode(Node):
    def __init__(self, socket_xr: zmq.Socket):
        super().__init__("xr_image_sync_node_2")
        self.socket_xr = socket_xr
        self._last_send_time = 0.0   # 上次发送时间戳

        # 配置 QoS：只保留最新1帧，处理不过来直接丢弃旧数据
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.VOLATILE,
        )

        # 使用 message_filters 对左右图做时间近似同步
        self.left_sub  = Subscriber(self, CompressedImage, LEFT_TOPIC, qos_profile=qos)
        self.right_sub = Subscriber(self, CompressedImage, RIGHT_TOPIC, qos_profile=qos)

        self.sync = ApproximateTimeSynchronizer(
            [self.left_sub, self.right_sub],
            queue_size=2,
            slop=0.05,          # 50ms 时间容忍
        )
        self.sync.registerCallback(self.sync_callback)
        logger.info("ImageSyncNode 已启动，等待图像...")

    def sync_callback(self, left_msg: CompressedImage, right_msg: CompressedImage):
        # 采样控制：未到发送间隔直接丢弃
        now = time.time()
        if now - self._last_send_time < SEND_INTERVAL:
            return
        self._last_send_time = now

        left_img  = decode_compressed(left_msg)
        right_img = decode_compressed(right_msg)

        if left_img is None or right_img is None:
            logger.warning("图像解码失败，跳过本帧")
            return

        # try:
        #     stitch_and_send(left_img, right_img, self.socket_xr)
        #     logger.info("已发送拼接图像")
        # except Exception as e:
        #     logger.error(f"发送失败: {e}")


def main():
    rclpy.init()
    socket_xr = init_socket_xr()
    logger.info("ZMQ PUB socket 已绑定 tcp://*:5300")

    node = ImageSyncNode(socket_xr)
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

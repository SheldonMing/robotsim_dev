import time
import cv2
import numpy as np
import zmq
import pyrealsense2 as rs
import threading

# --------------------- 配置 ---------------------
SEND_FPS = 30
ZMQ_ADDR = "tcp://127.0.0.1:4081"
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

def realsense_send_loop(addr=ZMQ_ADDR, fps=SEND_FPS):
    # ZMQ PUB
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUB)
    sock.bind(addr)

    # RealSense 初始化
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)

    interval = 1.0 / fps
    last_time = time.time()

    try:
        while True:
            if time.time() - last_time < interval:
                time.sleep(0.001)
                continue
            last_time = time.time()

            # 获取帧
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            # 转成 numpy
            color_img = np.asanyarray(color_frame.get_data())
            depth_img = np.asanyarray(depth_frame.get_data())
            depth_img = cv2.convertScaleAbs(depth_img, alpha=0.03)  # 可视化

            # 填充为正方形 + resize 256
            color_img_sq = resize_pad_square(color_img, TARGET_SIZE)
            depth_img_sq = resize_pad_square(depth_img, TARGET_SIZE)

            # JPEG 编码
            _, color_bytes = cv2.imencode(".jpg", color_img_sq, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            _, depth_bytes = cv2.imencode(".jpg", depth_img_sq, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

            # ZMQ 发送
            sock.send_multipart([b"color_depth", color_bytes.tobytes(), depth_bytes.tobytes()])
    finally:
        pipeline.stop()
        sock.close()
        ctx.term()

class RealsenseSubscriber:
    def __init__(self, addr=ZMQ_ADDR):
        ctx = zmq.Context.instance()
        self.sock = ctx.socket(zmq.SUB)
        self.sock.connect(addr)
        self.sock.setsockopt(zmq.SUBSCRIBE, b"color_depth")

        # 缓存上一帧
        self._last_color = None
        self._last_depth = None

    def get_latest(self):
        """
        非阻塞接收，如果没有新帧返回上一帧
        """
        try:
            while True:
                parts = self.sock.recv_multipart(flags=zmq.NOBLOCK)
                if len(parts) != 3:
                    break
                _, color_data, depth_data = parts
                color_img = cv2.imdecode(np.frombuffer(color_data, np.uint8), cv2.IMREAD_COLOR)
                depth_img = cv2.imdecode(np.frombuffer(depth_data, np.uint8), cv2.IMREAD_COLOR)
                if color_img is not None:
                    self._last_color = color_img
                if depth_img is not None:
                    self._last_depth = depth_img
        except zmq.Again:
            pass
        except Exception as e:
            print(f"接收异常: {e}")
        return self._last_color, self._last_depth

if __name__ == "__main__":
    # 启动发送线程
    # import pyrealsense2 as rs

    # ctx = rs.context()
    # devices = ctx.query_devices()

    # serials = [dev.get_info(rs.camera_info.serial_number) for dev in devices]
    # print("Found RealSense devices:", serials)

    # assert len(serials) >= 2, "至少需要两个 RealSense"

    t = threading.Thread(target=realsense_send_loop, daemon=True)
    t.start()

    # 创建接收器
    sub = RealsenseSubscriber()

    while True:
        start = time.time()
        color, depth = sub.get_latest()
        end = time.time()
        print(end - start)
        if color is not None and depth is not None:
            cv2.imshow("Color", color)
            cv2.imshow("Depth", depth)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cv2.destroyAllWindows()

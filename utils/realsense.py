import time
import cv2
import numpy as np
import pyrealsense2 as rs
import zmq
import threading  # 核心：改用threading创建图像获取线程
from queue import Queue, Empty  # 线程安全队列，用于存储最新图像

# 全局配置参数
ESC_KEY = 27
PRINT_INTERVAL = 1  # 深度中心距离打印间隔（秒）
MIN_DEPTH = 0.1  # 最小有效深度（0.1米）
MAX_DEPTH = 5.0  # 最大有效深度（5.0米）
BIND_ADDR = "tcp://*:8052"
CONNECT_ADDR = "tcp://127.0.0.1:8052"
JPEG_QUALITY = 80
SEND_FPS = 30
DEFAULT_TARGET_SIZE = (256, 256)
MAX_QUEUE_SIZE = 1  # 队列仅保留1帧，确保始终是最新图像

# ---------------------- 图像填充+缩放工具函数（不变） ----------------------
def resize_and_pad_image(img, target_size=(640, 480), pad_color=(0, 0, 0)):
    if img is None or len(img.shape) != 3:
        return None
    
    h, w = img.shape[:2]
    target_w, target_h = target_size
    input_aspect = w / h
    target_aspect = target_w / target_h

    if input_aspect > target_aspect:
        new_w = target_w
        new_h = int(new_w / input_aspect)
    else:
        new_h = target_h
        new_w = int(new_h * input_aspect)
    
    resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left
    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top

    padded_img = cv2.copyMakeBorder(
        resized_img,
        pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT,
        value=pad_color
    )

    return padded_img if padded_img.shape[:2] == (target_h, target_w) else None

# ---------------------- TemporalFilter（不变） ----------------------
class TemporalFilter:
    def __init__(self, alpha):
        self.alpha = alpha
        self.previous_frame = None

    def process(self, frame):
        if self.previous_frame is None:
            result = frame
        else:
            result = cv2.addWeighted(frame, self.alpha, self.previous_frame, 1 - self.alpha, 0)
        self.previous_frame = result
        return result

# ---------------------- RealSenseColorDepthCamera（不变） ----------------------
class RealSenseColorDepthCamera:
    def __init__(self,
                 color_resolution=(640, 480),
                 depth_resolution=(640, 480),
                 fps=30,
                 depth_alpha=0.5,
                 align_depth_to_color=True):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.align = None
        self.depth_scale = 1.0
        self.temporal_filter = TemporalFilter(alpha=depth_alpha)
        self.last_print_time = time.time()
        self._init_config(color_resolution, depth_resolution, fps, align_depth_to_color)
        self._start_pipeline()

    def _init_config(self, color_res, depth_res, fps, align_depth_to_color):
        color_w, color_h = color_res
        depth_w, depth_h = depth_res
        self.config.enable_stream(rs.stream.color, color_w, color_h, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, depth_w, depth_h, rs.format.z16, fps)
        if align_depth_to_color:
            self.align = rs.align(rs.stream.color)

    def _start_pipeline(self):
        try:
            profile = self.pipeline.start(self.config)
            depth_sensor = profile.get_device().first_depth_sensor()
            self.depth_scale = depth_sensor.get_depth_scale()
        except Exception as e:
            print(f"❌ 相机启动失败: {e}")
            self.pipeline.stop()
            raise e

    def _process_frames(self):
        frames = self.pipeline.wait_for_frames()
        if frames is None:
            return None, None
        if self.align is not None:
            frames = self.align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            return None, None
        return color_frame, depth_frame

    def get_color_depth(self):
        try:
            color_frame, depth_frame = self._process_frames()
            if color_frame is None or depth_frame is None:
                return None, None, None
            color_image = np.asanyarray(color_frame.get_data())
            depth_data, depth_image = self._process_depth_frame(depth_frame)
            return color_image, depth_data, depth_image
        except Exception as e:
            print(f"❌ 获取/处理帧失败: {e}")
            return None, None, None

    def _process_depth_frame(self, depth_frame):
        depth_data_raw = np.asanyarray(depth_frame.get_data(), dtype=np.uint16)
        depth_data_meters = depth_data_raw.astype(np.float32) * self.depth_scale
        depth_data_valid = np.where(
            (depth_data_meters >= MIN_DEPTH) & (depth_data_meters <= MAX_DEPTH),
            depth_data_meters,
            0.0
        ).astype(np.float32)
        depth_data_uint16 = np.where(
            depth_data_valid > 0,
            (depth_data_valid / self.depth_scale).astype(np.uint16),
            0
        )
        depth_data_filtered = self.temporal_filter.process(depth_data_uint16)
        self._print_center_depth(depth_data_filtered)
        depth_image = cv2.normalize(
            depth_data_filtered, None, 0, 255,
            cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )
        depth_image = cv2.applyColorMap(depth_image, cv2.COLORMAP_JET)
        depth_data_final = depth_data_filtered.astype(np.float32) * self.depth_scale
        depth_data_final[depth_data_filtered == 0] = 0.0
        return depth_data_final, depth_image

    def _print_center_depth(self, depth_data_uint16):
        height, width = depth_data_uint16.shape
        center_y, center_x = int(height / 2), int(width / 2)
        center_depth_uint16 = depth_data_uint16[center_y, center_x]
        center_distance_m = center_depth_uint16 * self.depth_scale if center_depth_uint16 > 0 else 0.0
        current_time = time.time()
        if current_time - self.last_print_time >= PRINT_INTERVAL:
            self.last_print_time = current_time

    def stop(self):
        self.pipeline.stop()
        cv2.destroyAllWindows()

# ---------------------- 核心修改：线程版图像获取（无进程层级限制，不卡顿） ----------------------
def camera_capture_worker(camera, img_queue, target_size, stop_flag):
    """
    独立线程：持续采集图像，预处理后更新队列（仅保留最新帧）
    :param camera: RealSense相机实例
    :param img_queue: 线程安全队列，存储最新彩色图+深度图
    :param target_size: 目标图像尺寸
    :param stop_flag: 线程停止标记（列表，实现可变对象传参）
    """
    while not stop_flag[0]:  # 列表作为可变标记，线程间共享修改
        # 1. 采集相机帧
        color_img, depth_data, depth_img = camera.get_color_depth()
        if color_img is None or depth_img is None:
            time.sleep(0.001)
            continue

        depth_data = depth_data * 512
        depth_img = depth_data.astype(np.uint8)
        depth_img = cv2.cvtColor(depth_img, cv2.COLOR_GRAY2BGR)

        # 2. 尺寸适配预处理
        color_img_unified = resize_and_pad_image(color_img, target_size=target_size)
        depth_img_unified = resize_and_pad_image(depth_img, target_size=target_size)
        if color_img_unified is None or depth_img_unified is None:
            time.sleep(0.001)
            continue

        # 3. 更新队列：丢弃旧帧，存入最新帧（确保队列始终只有1帧，不堆积）
        with img_queue.mutex:  # 队列锁，确保线程安全
            img_queue.queue.clear()
        try:
            img_queue.put_nowait((color_img_unified, depth_img_unified))
        except:
            pass

        # 轻微延时，降低CPU占用，不影响实时性
        time.sleep(0.001)

# ---------------------- 推流服务（线程版图像获取，无卡顿） ----------------------
def realsense_image_stream_service(
    bind_addr=BIND_ADDR,
    jpeg_quality=JPEG_QUALITY,
    send_fps=SEND_FPS,
    target_size=DEFAULT_TARGET_SIZE,
):
    # 1. 初始化相机
    try:
        camera = RealSenseColorDepthCamera(
            color_resolution=(640, 480),
            depth_resolution=(640, 480),
            fps=30,
            depth_alpha=0.5,
            align_depth_to_color=True
        )
    except Exception as e:
        print(f"❌ 相机初始化失败: {e}")
        return

    # 2. 初始化队列和线程停止标记（列表：可变对象，支持线程间修改）
    img_queue = Queue(maxsize=MAX_QUEUE_SIZE)
    stop_flag = [False]  # 替代Event，更轻量，避免线程阻塞

    # 3. 启动图像获取线程（核心：线程无守护进程层级限制，不卡顿）
    capture_thread = threading.Thread(
        target=camera_capture_worker,
        args=(camera, img_queue, target_size, stop_flag),
        daemon=True  # 线程设为守护，主进程退出时自动终止
    )
    capture_thread.start()

    # 4. 初始化ZMQ推流
    ctx = zmq.Context()
    socket = ctx.socket(zmq.PUB)
    try:
        socket.bind(bind_addr)
    except Exception as e:
        print(f"❌ ZMQ绑定失败: {e}")
        stop_flag[0] = True
        camera.stop()
        return

    interval = 1.0 / send_fps
    last_time = time.time()

    try:
        while True:
            # 控制推流帧率，不等待相机采集
            if time.time() - last_time < interval:
                time.sleep(0.001)
                continue
            last_time = time.time()

            # 5. 从队列读取最新图像（非阻塞，无帧则跳过，不卡顿）
            color_img_unified = None
            depth_img_unified = None
            try:
                color_img_unified, depth_img_unified = img_queue.get_nowait()
            except Empty:
                continue

            # 6. JPEG编码
            ok_color, encoded_color = cv2.imencode(
                ".jpg",
                color_img_unified,
                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
            )
            ok_depth, encoded_depth = cv2.imencode(
                ".jpg",
                depth_img_unified,
                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
            )

            # 7. 一次性推送最新图像
            if ok_color and ok_depth:
                try:
                    socket.send_multipart([
                        b"color_depth_pair",
                        encoded_color.tobytes(),
                        encoded_depth.tobytes()
                    ])
                except Exception as e:
                    print(f"⚠️ 推送失败: {e}")
                    continue
    except KeyboardInterrupt:
        print("🔴 接收到键盘中断，停止推流...")
    finally:
        # 8. 优雅停止线程和释放资源
        stop_flag[0] = True
        capture_thread.join(timeout=2)  # 等待线程终止
        camera.stop()
        socket.close()
        ctx.term()
        print("✅ 推流服务已停止，资源已释放")

# ---------------------- 启动推流服务（无进程层级限制） ----------------------
def start_realsense_image_service(target_size=DEFAULT_TARGET_SIZE):
    # 直接启动推流服务（线程版，无需多进程，不卡顿）
    p = threading.Thread(
        target=realsense_image_stream_service,
        kwargs={"target_size": target_size},
        daemon=True
    )
    p.start()
    return p

# ---------------------- 订阅器（不变） ----------------------
class RealsenseImagePairSubscriber:
    def __init__(self, connect_addr=CONNECT_ADDR):
        ctx = zmq.Context.instance()
        self.sock = ctx.socket(zmq.SUB)
        self.sock.connect(connect_addr)
        self.sock.setsockopt(zmq.SUBSCRIBE, b"color_depth_pair")

    def recv_image_pair(self):
        """一次性接收彩色图和深度图，返回（彩色图，深度图）"""
        try:
            parts = self.sock.recv_multipart(flags=zmq.NOBLOCK)
            if len(parts) != 3:
                print("⚠️ 接收消息格式错误，无法解析双图")
                return None, None

            _, color_data, depth_data = parts

            color_img = cv2.imdecode(np.frombuffer(color_data, np.uint8), cv2.IMREAD_COLOR)
            depth_img = cv2.imdecode(np.frombuffer(depth_data, np.uint8), cv2.IMREAD_COLOR)

            return color_img, depth_img
        except Exception as e:
            print(f"⚠️ 接收/解析双图异常：{e}")
            return None, None

# ---------------------- 测试用例（线程版，无卡顿） ----------------------
def test_realsense_pair_stream(target_size=DEFAULT_TARGET_SIZE):
    print("🚀 启动RealSense双图一次性推送测试...")
    
    # 启动推流服务（线程版，无进程层级限制，不卡顿）
    stream_thread = start_realsense_image_service(target_size=target_size)
    time.sleep(2)  # 等待服务初始化
    print("✅ 推流服务线程已启动")
    
    # 初始化订阅器
    try:
        sub = RealsenseImagePairSubscriber()
        print("✅ 订阅器初始化成功，开始接收双图...")
    except Exception as e:
        print(f"❌ 订阅器初始化失败: {e}")
        return
    
    # 初始化显示窗口
    target_w, target_h = target_size
    cv2.namedWindow("Test - Color Image", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Test - Depth Image", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Test - Color Image", target_w, target_h)
    cv2.resizeWindow("Test - Depth Image", target_w, target_h)
    
    try:
        while True:
            recv_start = time.time()
            color_img, depth_img = sub.recv_image_pair()
            recv_cost = (time.time() - recv_start) * 1000

            if color_img is None or depth_img is None:
                time.sleep(0.001)
                continue

            print(f"📥 一次性接收双图耗时: {recv_cost:.2f} ms | 统一分辨率: {color_img.shape[1]}x{color_img.shape[0]}")

            cv2.imshow("Test - Color Image", color_img)
            cv2.imshow("Test - Depth Image", depth_img)

            # 按键控制
            key = cv2.waitKey(1) & 0xFF
            if key == ESC_KEY:
                print("🔴 接收到退出指令，停止测试...")
                break
            elif key == ord('s'):
                cv2.imwrite("test_pair_color.jpg", color_img)
                cv2.imwrite("test_pair_depth.jpg", depth_img)
                print("💾 双图已保存为 test_pair_color.jpg / test_pair_depth.jpg")
    
    except Exception as e:
        print(f"❌ 测试过程中出现异常: {e}")
    
    # 释放资源
    finally:
        cv2.destroyAllWindows()
        # 等待推流线程终止
        stream_thread.join(timeout=5)
        print("✅ 测试结束，所有线程已停止，资源已释放")

if __name__ == "__main__":
    test_realsense_pair_stream()

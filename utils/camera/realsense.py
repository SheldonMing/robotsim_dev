import time
import cv2
import numpy as np
import zmq
import pyrealsense2 as rs
import threading
from typing import Dict, Optional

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

def realsense_send_loop(camera_serial: str, port: int, fps=SEND_FPS, resize_flag=True):
    """
    单个RealSense相机的发送循环（绑定独立端口）
    :param camera_serial: 相机序列号
    :param port: 该相机使用的ZMQ端口
    """
    # 构建该相机的独立ZMQ地址
    zmq_addr = f"tcp://127.0.0.1:{port}"
    
    # ZMQ PUB - 绑定独立端口
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUB)
    sock.bind(zmq_addr)
    print(f"相机 {camera_serial} 绑定ZMQ端口: {port}")
    
    # RealSense 初始化（指定序列号）
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(camera_serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    
    try:
        profile = pipeline.start(config)
        print(f"相机 {camera_serial} 启动成功")
        
        interval = 1.0 / fps
        last_time = time.time()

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
            if resize_flag:
                color_img_sq = resize_pad_square(color_img, TARGET_SIZE)
                depth_img_sq = resize_pad_square(depth_img, TARGET_SIZE)
            else:
                color_img_sq = color_img
                depth_img_sq = depth_img

            # JPEG 编码
            _, color_bytes = cv2.imencode(".jpg", color_img_sq, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            _, depth_bytes = cv2.imencode(".jpg", depth_img_sq, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

            # ZMQ 发送（简化消息格式，因为端口已区分相机）
            sock.send_multipart([b"color_depth", color_bytes.tobytes(), depth_bytes.tobytes()])
            
    except Exception as e:
        print(f"相机 {camera_serial} (端口{port}) 运行出错: {e}")
    finally:
        pipeline.stop()
        print(f"相机 {camera_serial} (端口{port}) 已停止")
        sock.close()
        ctx.term()

class MultiRealsenseSubscriber:
    """支持多端口多相机的接收器"""
    def __init__(self, serial_port_map: Dict[str, int]):
        """
        :param serial_port_map: 相机序列号到端口的映射字典，如 {"12345": 4081, "67890": 4082}
        """
        self.serial_port_map = serial_port_map
        # 为每个相机创建独立的ZMQ SUB套接字
        self.sockets: Dict[str, zmq.Socket] = {}
        self.ctx = zmq.Context.instance()
        
        # 缓存每个相机的最新帧
        self._camera_frames: Dict[str, tuple[Optional[np.ndarray], Optional[np.ndarray]]] = {}
        
        # 初始化每个相机的连接
        for serial, port in serial_port_map.items():
            sock = self.ctx.socket(zmq.SUB)
            zmq_addr = f"tcp://127.0.0.1:{port}"
            sock.connect(zmq_addr)
            sock.setsockopt(zmq.SUBSCRIBE, b"color_depth")
            self.sockets[serial] = sock
            print(f"接收器连接相机 {serial} 端口 {port}")

    def get_latest(self, camera_serial: Optional[str] = None):
        """
        非阻塞接收指定/所有相机的新帧
        :param camera_serial: 指定相机序列号，返回该相机帧；None返回所有相机帧
        :return: 指定相机的(color, depth) 或 所有相机的字典{serial: (color, depth)}
        """
        # 遍历所有相机的套接字接收数据
        for serial, sock in self.sockets.items():
            try:
                while True:
                    parts = sock.recv_multipart(flags=zmq.NOBLOCK)
                    if len(parts) != 3:  # 主题 + 彩色 + 深度
                        continue
                    _, color_data, depth_data = parts
                    
                    # 解码图像
                    color_img = cv2.imdecode(np.frombuffer(color_data, np.uint8), cv2.IMREAD_COLOR)
                    depth_img = cv2.imdecode(np.frombuffer(depth_data, np.uint8), cv2.IMREAD_COLOR)
                    
                    # 更新缓存
                    self._camera_frames[serial] = (color_img, depth_img)
                    
            except zmq.Again:
                # 该相机暂无新数据，继续下一个
                continue
            except Exception as e:
                print(f"接收相机 {serial} 数据异常: {e}")
        
        # 返回指定相机或所有相机的帧
        if camera_serial:
            return self._camera_frames.get(camera_serial, (None, None))
        else:
            return self._camera_frames.copy()
    
    def close(self):
        """关闭所有套接字"""
        for sock in self.sockets.values():
            sock.close()
        self.ctx.term()

def list_realsense_devices() -> list[str]:
    """列出所有已连接的RealSense相机序列号"""
    ctx = rs.context()
    devices = ctx.query_devices()
    serials = [dev.get_info(rs.camera_info.serial_number) for dev in devices]
    print(f"检测到 {len(serials)} 个RealSense相机: {serials}")
    return serials

if __name__ == "__main__":
    # 1. 列出所有可用的RealSense相机
    camera_serials = list_realsense_devices()
    if not camera_serials:
        print("未检测到RealSense相机！")
        exit(1)
    
    # 2. 为每个相机分配独立端口并创建映射关系
    serial_port_map = {}
    for idx, serial in enumerate(camera_serials):
        port = BASE_ZMQ_PORT + idx  # 基础端口递增：4081, 4082, 4083...
        serial_port_map[serial] = port
    
    # 3. 为每个相机启动独立的发送线程（绑定对应端口）
    threads = []
    for serial, port in serial_port_map.items():
        t = threading.Thread(
            target=realsense_send_loop,
            args=(serial, port, SEND_FPS),
            daemon=True
        )
        t.start()
        threads.append(t)
    
    # 等待所有发送线程启动完成
    time.sleep(1)
    
    # 4. 创建多端口多相机接收器
    sub = MultiRealsenseSubscriber(serial_port_map)
    
    # 5. 循环接收并显示所有相机的画面
    window_names = {}  # 缓存窗口名，避免重复创建
    try:
        while True:
            # 获取所有相机的最新帧
            start = time.time()
            all_frames = sub.get_latest()
            end = time.time()
            # print(f"💡 接收图像耗时: {(end - start)*1000}")
            
            # # 显示每个相机的画面
            # for serial, (color, depth) in all_frames.items():
            #     port = serial_port_map[serial]
            #     if color is not None:
            #         color_win = f"Color - {serial} (Port:{port})"
            #         window_names[color_win] = True
            #         cv2.imshow(color_win, color)
                
            #     if depth is not None:
            #         depth_win = f"Depth - {serial} (Port:{port})"
            #         window_names[depth_win] = True
            #         cv2.imshow(depth_win, depth)
            
            # # 按键退出（ESC）
            # key = cv2.waitKey(1) & 0xFF
            # if key == 27:
            #     break
                
            # 清理已断开相机的窗口
            current_serials = set(all_frames.keys())
            for win_name in list(window_names.keys()):
                if not any(serial in win_name for serial in current_serials):
                    cv2.destroyWindow(win_name)
                    del window_names[win_name]
                    
    finally:
        sub.close()
        cv2.destroyAllWindows()
        print("程序已退出")
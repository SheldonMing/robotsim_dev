import zmq
import numpy as np
import cv2
import time
import threading
from loguru import logger
from typing import Optional, Tuple


class OrbbecZmqCamera:
    """
    模拟Orbbec相机的ZMQ图像接收类
    - 内部线程循环接收最新图像，缓存到内存
    - 外部调用get_latest_frame()立即返回最新结果（非阻塞）
    """
    def __init__(self, zmq_addr: str = "tcp://localhost:5301"):
        """
        初始化相机
        :param zmq_addr: ZMQ订阅地址
        """
        self.zmq_addr = zmq_addr
        self._latest_frame: Optional[np.ndarray] = None  # 缓存最新帧
        self._running = False  # 运行状态标志
        self._thread: Optional[threading.Thread] = None  # 接收线程
        self._lock = threading.Lock()  # 线程安全锁

        # ZMQ配置
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        # 关键优化：只保留最新帧，丢弃旧数据
        self._socket.setsockopt(zmq.RCVHWM, 1)        # 接收队列高水位线设为1
        self._socket.setsockopt(zmq.CONFLATE, 1)      # 只保留最新消息
        self._socket.connect(self.zmq_addr)
        self._socket.setsockopt_string(zmq.SUBSCRIBE, "")  # 订阅所有消息

        logger.info(f"Orbbec ZMQ相机初始化完成，连接地址: {zmq_addr}")

    def _receive_loop(self):
        """内部接收循环（线程执行）"""
        logger.info("开始图像接收循环...")
        while self._running:
            try:
                # 非阻塞接收（超时10ms，避免线程卡死）
                if self._socket.poll(timeout=10) > 0:
                    start = time.time()
                    # 接收图像字节数据
                    img_bytes = self._socket.recv(zmq.NOBLOCK)
                    # 解码图像
                    arr = np.frombuffer(img_bytes, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
                    elapsed = time.time() - start

                    if img is not None:
                        # 线程安全更新最新帧
                        with self._lock:
                            self._latest_frame = img
                        logger.debug(f"更新最新帧: shape={img.shape} 耗时={elapsed*1000:.1f}ms")
                    else:
                        logger.warning("图像解码失败，跳过本帧")
                else:
                    # 无数据时短暂休眠，降低CPU占用
                    time.sleep(0.005)

            except zmq.ZMQError as e:
                if self._running:  # 仅在运行中时记录错误
                    logger.error(f"ZMQ接收错误: {e}")
                    time.sleep(0.1)
            except Exception as e:
                if self._running:
                    logger.error(f"接收循环异常: {e}")
                    time.sleep(0.1)

        logger.info("图像接收循环已停止")

    def start(self):
        """启动接收线程"""
        if not self._running:
            self._running = True
            self._thread = threading.Thread(target=self._receive_loop, daemon=True)
            self._thread.start()
            logger.info("Orbbec ZMQ相机已启动")

    def stop(self):
        """停止接收线程并释放资源"""
        if self._running:
            self._running = False
            # 等待线程结束
            if self._thread is not None:
                self._thread.join(timeout=2.0)
            # 释放ZMQ资源
            self._socket.close()
            self._context.term()
            # 清空缓存
            with self._lock:
                self._latest_frame = None
            logger.info("Orbbec ZMQ相机已停止")

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """
        外部接口：立即返回最新帧（非阻塞）
        :return: 最新图像数组（BGR/BGRA格式），无数据时返回None
        """
        with self._lock:
            # 返回最新帧的副本（避免外部修改影响内部缓存）
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def is_running(self) -> bool:
        """检查相机是否正在运行"""
        return self._running

    def __del__(self):
        """析构函数：确保资源释放"""
        self.stop()


# ===================== 测试示例 =====================
def test_camera():
    """测试OrbbecZmqCamera类"""
    # 1. 初始化相机（替换为实际发送端IP）
    camera = OrbbecZmqCamera(zmq_addr="tcp://localhost:5301")
    # 2. 启动接收线程
    camera.start()

    try:
        # 3. 模拟外部循环请求最新帧
        while True:
            # 立即获取最新帧（非阻塞）
            frame = camera.get_latest_frame()
            
            if frame is not None:
                # 缩小显示（适配屏幕）
                h, w = frame.shape[:2]
                disp = cv2.resize(frame, (w // 2, h // 2)) if w > 1920 else frame
                cv2.imshow("Orbbec ZMQ Camera - Latest Frame", disp)
            
            # 按 q/ESC 退出
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                logger.info("用户退出测试")
                break
            
            # 模拟外部程序的其他逻辑
            time.sleep(0.01)

    except KeyboardInterrupt:
        logger.info("收到中断信号，退出测试")
    finally:
        # 4. 停止相机并释放资源
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    test_camera()
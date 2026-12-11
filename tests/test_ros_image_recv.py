"""
单测：接收 test_xr_image_sync.py 发出的拼接图像，并用 OpenCV 实时展示。
运行前请先启动发送端：
    python tests/test_xr_image_sync.py
"""
import zmq
import numpy as np
import cv2
import time
from loguru import logger

ZMQ_ADDR = "tcp://localhost:5300"


def main():
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    
    # 接收端优化：只接收最新帧，丢弃旧数据
    socket.setsockopt(zmq.RCVHWM, 1)       # 接收队列高水位线设为1
    socket.setsockopt(zmq.CONFLATE, 1)     # 只保留最新消息（关键！）
    
    socket.connect(ZMQ_ADDR)
    socket.setsockopt_string(zmq.SUBSCRIBE, "")  # 订阅所有消息
    logger.info(f"已连接到 {ZMQ_ADDR}，等待图像...")

    while True:
        try:
            start = time.time()

            # 接收图像字节
            img_bytes = socket.recv()

            # 解码为 numpy 图像（支持 BGR / BGRA）
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)

            elapsed = time.time() - start

            if img is None:
                logger.warning("图像解码失败，跳过本帧")
                continue

            logger.info(f"收到图像 shape={img.shape}  耗时={elapsed*1000:.1f}ms")

            # 展示（窗口过大时缩小显示）
            h, w = img.shape[:2]
            disp = cv2.resize(img, (w // 2, h // 2)) if w > 1920 else img
            cv2.imshow("XR Stitched Image", disp)

            # 按 q 或 ESC 退出
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                logger.info("用户退出")
                break

        except KeyboardInterrupt:
            logger.info("收到中断信号，退出")
            break
        except Exception as e:
            logger.error(f"错误: {e}")
            break

    socket.close()
    context.term()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

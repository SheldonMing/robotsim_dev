import zmq
import numpy as np
import cv2
import time
from loguru import logger


# 创建 ZMQ 上下文和订阅套接字
context = zmq.Context()
socket_xr = context.socket(zmq.SUB)
socket_xr.connect("tcp://localhost:5310")
socket_xr.setsockopt_string(zmq.SUBSCRIBE, "")  # 订阅所有消息

print("正在等待接收图像...")

while True:
    try:
        start = time.time()
        
        # 接收图像数据
        img_bytes = socket_xr.recv()
        img_with_alpha = None
        
        # 将字节数据解码为图像
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        img_with_alpha = cv2.imdecode(img_array, cv2.IMREAD_UNCHANGED)
        
        # 计算接收和解码时间
        end_t = time.time()
        
        if img_with_alpha is not None:
            logger.info(f"Receive time: {end_t - start:.4f} seconds, Image shape: {img_with_alpha.shape}")
        else:
            logger.info(f"Receive time: {end_t - start:.4f} seconds, Image decode failed")
    
    except KeyboardInterrupt:
        logger.info("\n接收中断")
        break
    except Exception as e:
        logger.info(f"错误: {e}")
        break

# 清理资源
socket_xr.close()
context.term()

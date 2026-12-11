import socket
import cv2
import numpy as np

def send_test_image(ip="192.168.1.7", port=12345, image_path=None):
    """
    单测：发送一张测试图像到指定 IP:PORT
    - image_path: 本地图片路径，如果为空则生成随机图像
    """
    # 创建 TCP 连接
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((ip, port))
    print(f"Connected to {ip}:{port}")

    # 准备图像
    if image_path:
        frame = cv2.imread(image_path)
        if frame is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
    else:
        # 生成随机图像 (480x640 BGR)
        frame = np.random.randint(0, 256, (2560, 720, 3), dtype=np.uint8)

    # 压缩 JPEG
    success, jpg = cv2.imencode(".jpg", frame)
    if not success:
        raise RuntimeError("Failed to encode image")

    data = jpg.tobytes()
    length_bytes = len(data).to_bytes(4, byteorder="big")

    # 发送长度 + 数据
    sock.sendall(length_bytes + data)
    print(f"Sent image of {len(data)} bytes")

    sock.close()
    print("Connection closed")

if __name__ == "__main__":
    # 测试发送随机图像
    send_test_image()
    # 或者发送本地图片
    # send_test_image(image_path="test.jpg")

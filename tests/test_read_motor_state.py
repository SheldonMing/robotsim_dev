import zmq
import time
from datetime import datetime
import json

HOST = "192.168.5.34"
STATE_PORT = 5555
TRANSPORT = "tcp"   # or "ipc"

def main():
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)

    if TRANSPORT == "ipc":
        addr = f"ipc:///tmp/{STATE_PORT}.ipc"
    else:
        addr = f"tcp://{HOST}:{STATE_PORT}"

    sub.connect(addr)
    sub.setsockopt_string(zmq.SUBSCRIBE, "")  # Subscribe to all messages
    sub.setsockopt(zmq.RCVTIMEO, 1000)        # 1 second timeout
    sub.setsockopt(zmq.CONFLATE, 1)           # Only keep the latest message

    print(f"[RAW SUB] listening on {addr}")

    try:
        while True:
            try:
                # time.sleep(0.1)
                # Polling and blocking for new data
                msg = sub.recv()  # This will receive the most recent message
                
                # 将字节流解码为字符串
                msg_str = msg.decode(encoding="utf-8")
                
                # 将字符串解析为字典
                msg_dict = json.loads(msg_str)

                # 打印原始接收数据和长度
                ts = time.time()
                print(f"Received message: {msg_dict}")
                print(f"[{datetime.now().isoformat()}] recv {len(msg)} bytes")
                
            except zmq.Again:
                # 超时无数据时的处理
                print("[WARN] no data received within timeout")
                
    except KeyboardInterrupt:
        print("Exiting...")

    finally:
        sub.close()
        ctx.term()

if __name__ == "__main__":
    main()

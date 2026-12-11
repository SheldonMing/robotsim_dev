# dealer_client.py
import zmq
import time
import sys
import json

context = zmq.Context()

socket = context.socket(zmq.DEALER)

client_id = sys.argv[1].encode()
socket.setsockopt(zmq.IDENTITY, client_id)

socket.connect("tcp://192.168.1.101:8848")

for i in range(100):
    # 方式1: send_multipart 发送多帧消息
    topic = b"control"
    data = json.dumps({"command": f"msg_{i}", "value": i}).encode()
    socket.send_multipart([topic, data])
    print(f"send multipart: [{topic}, {data}]")

    # 方式2: 单帧发送 (原方式)
    # socket.send(f"hello {i}".encode())

    time.sleep(0.01)
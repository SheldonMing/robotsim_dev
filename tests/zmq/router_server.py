# router_server.py
import zmq

context = zmq.Context()

socket = context.socket(zmq.ROUTER)
socket.bind("tcp://*:8848")

print("Router server started...")

while True:
    # ROUTER 会收到两部分
    identity, topic, message = socket.recv_multipart()

    print(f"recv from {identity}: {message}")

    # reply = b"ACK:" + message

    # 回复必须带 identity
    # socket.send_multipart([identity, reply])
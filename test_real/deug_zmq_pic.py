# client_sub.py
import zmq
import pickle
import cv2
import numpy as np

context = zmq.Context()
socket = context.socket(zmq.SUB)
socket.connect("tcp://服务器IP:5555")  # 如果本机就写 tcp://localhost:5555
socket.setsockopt_string(zmq.SUBSCRIBE, '')  # 订阅所有消息

while True:
    try:
        data = socket.recv()
        buffer = pickle.loads(data)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

        cv2.imshow("ZMQ Stream", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    except KeyboardInterrupt:
        break

cv2.destroyAllWindows()

import zmq
import numpy as np
import cv2
import time
context = zmq.Context()
socket_xr = context.socket(zmq.PUB)
socket_xr.bind("tcp://*:5300")


while True:
    start = time.time()
    draw_pic = np.ones((720, 2560, 3), dtype=np.uint8) * 255
    alpha_channel = np.ones((720, 2560), dtype=np.uint8) * 255
    img_with_alpha = np.dstack((draw_pic, alpha_channel))  
    _, buf = cv2.imencode('.jpg', img_with_alpha)
    end_t = time.time()
    socket_xr.send(buf.tobytes())
    print(f"Send time: {end_t - start} seconds")
    time.sleep(0.1 - (end_t - start))

import zmq
import time
ctx = zmq.Context()
s = ctx.socket(zmq.PULL)
s.bind("tcp://*:9966")
while True:
    start = time.time()
    recv_dict = s.recv_json()
    if recv_dict['id'] == "right":
        print(f"right: {recv_dict['pos']}")
    elif recv_dict['id'] == "left":
        print(f"left: {recv_dict['pos']}")
    end = time.time()
    print(f"time: {end - start}")
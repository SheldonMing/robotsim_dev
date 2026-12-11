import json
import threading
import time
from collections import deque
from typing import Optional

import zmq


class ArmStateSubscriber:
    """
    机械臂状态订阅器（支持 tcp / ipc）

    tcp:
        tcp://{host}:{port}

    ipc:
        ipc:///tmp/dm_motor_{port}.sock
    """

    def __init__(
        self,
        host: str = "192.168.2.100",
        right_port: int = 5555,
        left_port: int = 5565,
        transport: str = "tcp",      # "tcp" or "ipc"
        enable_right: bool = True,
        enable_left: bool = True,
        queue_size: int = 1,         # 只保留最新
        recv_timeout_ms: int = 1000,
    ):
        assert transport in ("tcp", "ipc")

        self.host = host
        self.right_port = right_port
        self.left_port = left_port
        self.transport = transport

        self.enable_right = enable_right
        self.enable_left = enable_left

        self.recv_timeout_ms = recv_timeout_ms

        self._ctx = zmq.Context()

        self._right_queue = deque(maxlen=queue_size)
        self._left_queue = deque(maxlen=queue_size)

        self._running = False
        self._threads = []

        self._right_socket = None
        self._left_socket = None

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _make_addr(self, port: int) -> str:
        if self.transport == "ipc":
            return f"ipc:///tmp/dm_motor_{port}.sock"
        else:
            return f"tcp://{self.host}:{port}"

    def _make_sub_socket(self, port: int) -> zmq.Socket:
        sock = self._ctx.socket(zmq.SUB)
        sock.connect(self._make_addr(port))
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.setsockopt(zmq.RCVTIMEO, self.recv_timeout_ms)
        sock.setsockopt(zmq.CONFLATE, 1)  # 永远只留最新
        print(f"[{self.transport}://{self.host}:{port}] connected")
        return sock

    def _recv_loop(self, sock: zmq.Socket, queue: deque, name: str):
        while self._running:
            try:
                start = time.time()
                msg = sock.recv()
                end = time.time()
                # print(start - end)
                payload = json.loads(msg.decode("utf-8"))
                queue.append(payload)
            except zmq.Again:
                continue
            except Exception as e:
                print(f"[{name}] recv error: {e}")

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def start(self):
        """启动订阅"""
        self._running = True

        if self.enable_right:
            self._right_socket = self._make_sub_socket(self.right_port)
            t = threading.Thread(
                target=self._recv_loop,
                args=(self._right_socket, self._right_queue, "RIGHT"),
                daemon=True,
            )
            t.start()
            self._threads.append(t)

        if self.enable_left:
            self._left_socket = self._make_sub_socket(self.left_port)
            t = threading.Thread(
                target=self._recv_loop,
                args=(self._left_socket, self._left_queue, "LEFT"),
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def stop(self):
        """停止订阅"""
        self._running = False
        time.sleep(0.05)

        if self._right_socket is not None:
            self._right_socket.close()
        if self._left_socket is not None:
            self._left_socket.close()

        self._ctx.term()

    # ------------------------------------------------------------------
    # data access
    # ------------------------------------------------------------------

    def get_latest_right(self) -> Optional[dict]:
        return self._right_queue[-1] if self._right_queue else None

    def get_latest_left(self) -> Optional[dict]:
        return self._left_queue[-1] if self._left_queue else None

    def get_latest(self):
        """(right, left)"""
        return self.get_latest_right(), self.get_latest_left()

if __name__ == "__main__":
    state_sub = ArmStateSubscriber(
        transport="tcp",
        right_port=5555,
        left_port=5565,
        # enable_left=False,
    )

    state_sub.start()

    while True:
        start = time.time()
        state, left_state = state_sub.get_latest()
        end = time.time()
        print(state, left_state)
        # print("time:", end - start)
        # if left_state is not None:
        #     print("left_state:", left_state['cartesians'])
        # if state:
        #     print("state:", state['cartesians'])
        time.sleep(0.01)
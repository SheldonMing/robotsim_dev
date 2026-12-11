"""机械臂状态订阅器：通过 ZMQ SUB 接收驱动板上报的关节/末端位姿。

数据流：驱动板 PUB  →  本模块 SUB  →  Robot.get_state() 拼装 24 维状态向量
两臂各占一条独立连接，互不干扰。全部为「只读」，本模块不发送任何数据。

设计要点：
  * CONFLATE=1：ZMQ 的合并模式，socket 内部只保留最后一帧，旧帧在传输层就被丢弃。
    这是控制回路的必备设置——控制只需要最新状态，积压的旧状态毫无价值。
  * deque(maxlen=1)：应用层再做一次「只留最新」，与 CONFLATE 形成双重保险。
  * 每臂一个守护线程：两路接收互不阻塞；某一路断连不影响另一路。
"""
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

    两种传输的差别：tcp 跨主机（连真机），ipc 走 Unix domain socket（本机进程间，
    省去 TCP 协议栈开销，延迟更低）。地址格式由 _make_addr 统一拼接。
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        right_port: int = 5555,
        left_port: int = 5565,
        transport: str = "tcp",      # "tcp" or "ipc"
        enable_right: bool = True,
        enable_left: bool = True,
        queue_size: int = 1,         # 只保留最新
        recv_timeout_ms: int = 1000,
    ):
        """参数说明。

        Args:
            host: 驱动板 IP（仅 tcp 模式使用）
            right_port / left_port: 左右臂状态端口
            transport: 传输层，"tcp" 或 "ipc"
            enable_right / enable_left: 是否启用对应臂的订阅（单臂调试时可关掉另一路）
            queue_size: 缓冲队列长度。取 1 即「只留最新帧」
            recv_timeout_ms: recv 超时（毫秒）。超时抛 zmq.Again，让线程有机会检查退出标志
        """
        assert transport in ("tcp", "ipc")

        self.host = host
        self.right_port = right_port
        self.left_port = left_port
        self.transport = transport

        self.enable_right = enable_right
        self.enable_left = enable_left

        self.recv_timeout_ms = recv_timeout_ms

        # 独立 Context（非 Context.instance()）：本模块的 socket 自成一套 I/O 线程，
        # 与进程内其他 ZMQ 组件隔离，stop() 时 term() 不会影响别人。
        self._ctx = zmq.Context()

        # maxlen=1 的 deque：append 自动挤掉旧元素，天然实现「最新值缓存」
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
        """按 transport 拼出端点地址。ipc 路径含端口号，保证两臂落在不同 socket 文件。"""
        if self.transport == "ipc":
            return f"ipc:///tmp/dm_motor_{port}.sock"
        else:
            return f"tcp://{self.host}:{port}"

    def _make_sub_socket(self, port: int) -> zmq.Socket:
        """创建并配置一个 SUB socket。

        SUB 是纯接收端，必须 connect 到对端 bind 的地址（本模块不 bind）。
        四个选项各自的作用：
          SUBSCRIBE ""    订阅空前缀 = 接收全部消息（ZMQ 的过滤是按前缀匹配）
          RCVTIMEO        接收超时，避免 recv 永久阻塞导致线程无法响应退出
          CONFLATE 1      传输层只保留最后一帧，抑制积压
        """
        sock = self._ctx.socket(zmq.SUB)
        sock.connect(self._make_addr(port))
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.setsockopt(zmq.RCVTIMEO, self.recv_timeout_ms)
        sock.setsockopt(zmq.CONFLATE, 1)  # 永远只留最新
        return sock

    def _recv_loop(self, sock: zmq.Socket, queue: deque, name: str):
        """单臂接收循环（运行在守护线程内）。

        载荷为 JSON 文本，解码后整帧 dict 入队。解码失败不中断循环——
        驱动板重启期间的半包/脏包不应让订阅器死掉。
        """
        while self._running:
            try:
                start = time.time()
                msg = sock.recv()
                end = time.time()
                # print(start - end)  # 遗留的耗时统计，未接线
                payload = json.loads(msg.decode("utf-8"))

                queue.append(payload)
            except zmq.Again:
                # 超时：本帧无数据属正常，回到循环顶部检查 _running
                continue
            except Exception as e:
                print(f"[{name}] recv error: {e}")

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def start(self):
        """启动订阅。按 enable_* 开关逐臂建 socket 并拉起守护线程。"""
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
        """停止订阅。

        注意：这里用 sleep(0.05) 给接收线程留出感知 _running=False 的时间，
        并未 join 线程，也没有处理 recv 阻塞最长 recv_timeout_ms 的情况。
        若调用方紧接着销毁 Context，理论上存在「线程仍在用 socket」的窗口。
        当前调用路径（进程退出前）不会碰到，重构时应改为 join。
        """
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
        """右臂最新一帧；尚未收到数据时返回 None。"""
        return self._right_queue[-1] if self._right_queue else None

    def get_latest_left(self) -> Optional[dict]:
        """左臂最新一帧；尚未收到数据时返回 None。"""
        return self._left_queue[-1] if self._left_queue else None

    def get_latest(self):
        """返回 (right, left) 二元组。

        顺序固定为「右、左」，上层 Robot.get_state 依赖此顺序填 24 维向量。
        """
        return self.get_latest_right(), self.get_latest_left()

if __name__ == "__main__":
    # 本机联调入口：持续打印双臂末端位姿，用于确认订阅链路是否打通
    state_sub = ArmStateSubscriber(
        transport="ipc",
        right_port=5555,
        left_port=5565,
        # enable_left=False,
    )

    state_sub.start()

    while True:
        start = time.time()
        state, left_state = state_sub.get_latest()
        end = time.time()
        print("time:", end - start)  # 读取耗时（本地取缓存，应在微秒级）
        if left_state is not None:
            print("left_state:", left_state['cartesians'])
        if state:
            print("state:", state['cartesians'])
        time.sleep(0.01)

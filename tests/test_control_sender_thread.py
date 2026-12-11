"""测试 ControlSenderThread 的收发功能"""
import json
import time
import threading
import sys
import os
from config.constants import ROBOT_CONTROL_ADDR

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import zmq
import pytest

from robot.robot import ControlSenderThread


class TestControlSenderThread:
    """ControlSenderThread 单元测试"""

    @pytest.fixture
    def zmq_context(self):
        """创建 ZMQ 上下文"""
        ctx = zmq.Context()
        yield ctx
        ctx.term()

    @pytest.fixture
    def pub_sub_pair(self, zmq_context):
        """创建 PUB/SUB 套接字对用于测试"""
        # 使用唯一的 IPC 地址避免冲突
        endpoint = f"ipc:///tmp/test_control_sender_{os.getpid()}_{time.time_ns()}"

        pub_socket = zmq_context.socket(zmq.PUB)
        pub_socket.bind(endpoint)

        sub_socket = zmq_context.socket(zmq.SUB)
        sub_socket.connect(endpoint)
        sub_socket.setsockopt_string(zmq.SUBSCRIBE, "control")
        sub_socket.setsockopt(zmq.RCVTIMEO, 3000)  # 3秒超时

        # 等待连接建立
        time.sleep(0.1)

        yield pub_socket, sub_socket

        sub_socket.close()
        pub_socket.close()

    def test_send_single_control_message(self, pub_sub_pair):
        """测试发送单条控制消息"""
        pub_socket, sub_socket = pub_sub_pair

        sender = ControlSenderThread(pub_socket)
        sender.start()

        try:
            # 发送控制命令
            test_msg = {
                "command": "body_ctl",
                "data": [1.0, 2.0, 3.0],
                "timestamp": time.time(),
            }
            sender.put_control(test_msg)

            # 接收并验证
            topic, data = sub_socket.recv_multipart()
            assert topic == b"control"
            received_msg = json.loads(data.decode("utf-8"))
            assert received_msg["command"] == "body_ctl"
            assert received_msg["data"] == [1.0, 2.0, 3.0]
        finally:
            sender.stop()

    def test_send_multiple_control_messages(self, pub_sub_pair):
        """测试连续发送多条控制消息"""
        pub_socket, sub_socket = pub_sub_pair

        sender = ControlSenderThread(pub_socket)
        sender.start()

        try:
            messages_to_send = [
                {"command": "start", "timestamp": time.time()},
                {"command": "body_ctl", "data": [1, 2, 3], "timestamp": time.time()},
                {"command": "back_zero", "timestamp": time.time()},
            ]

            for msg in messages_to_send:
                sender.put_control(msg)
                time.sleep(0.01)  # 短暂延时确保顺序

            # 接收并验证
            received = []
            for _ in range(len(messages_to_send)):
                try:
                    topic, data = sub_socket.recv_multipart()
                    received.append(json.loads(data.decode("utf-8")))
                except zmq.Again:
                    break

            assert len(received) == len(messages_to_send)
            assert received[0]["command"] == "start"
            assert received[1]["command"] == "body_ctl"
            assert received[2]["command"] == "back_zero"
        finally:
            sender.stop()

    def test_queue_full_behavior(self, pub_sub_pair):
        """测试队列满时的行为（应丢弃旧数据）"""
        pub_socket, sub_socket = pub_sub_pair

        # 创建小队列
        sender = ControlSenderThread(pub_socket, max_queue_size=2)
        # 不立即启动，让队列积压

        try:
            # 快速放入多条消息
            for i in range(5):
                sender.put_control({"command": f"msg_{i}", "timestamp": time.time()})

            # 启动发送线程
            sender.start()

            # 接收消息，验证队列满时旧消息被丢弃
            received = []
            for _ in range(5):
                try:
                    topic, data = sub_socket.recv_multipart()
                    received.append(json.loads(data.decode("utf-8")))
                except zmq.Again:
                    break

            # 由于队列大小为2，最多只能收到2条消息
            assert len(received) <= 2
        finally:
            sender.stop()

    def test_stop_thread(self, pub_sub_pair):
        """测试线程正常停止"""
        pub_socket, sub_socket = pub_sub_pair

        sender = ControlSenderThread(pub_socket)
        sender.start()

        assert sender.is_alive()

        sender.stop()

        # 等待线程结束
        time.sleep(0.2)
        assert not sender.is_alive()

    def test_thread_is_daemon(self, pub_sub_pair):
        """测试线程是守护线程"""
        pub_socket, _ = pub_sub_pair

        sender = ControlSenderThread(pub_socket)
        assert sender.daemon is True
        sender.stop()


def test_only_sender():
    ctx = zmq.Context()
    endpoint = ROBOT_CONTROL_ADDR

    pub_socket = ctx.socket(zmq.PUB)
    pub_socket.bind(endpoint)
    
    # 使用较大的发送间隔 (10ms = 100Hz)，确保订阅者能收到
    sender = ControlSenderThread(pub_socket, send_interval=0.005)
    sender.start()
    cnt = 10
    for i in range(cnt):
        sender.put_control({"command": f"msg_{i}", "timestamp": time.time()})
        time.sleep(0.1)
    
    time.sleep(2)

def test_only_sub():
    ctx = zmq.Context()
    endpoint = "tcp://192.168.1.101:8848"

    sub_socket = ctx.socket(zmq.SUB)
    sub_socket.connect(endpoint)
    sub_socket.setsockopt_string(zmq.SUBSCRIBE, "control")
    sub_socket.setsockopt(zmq.RCVTIMEO, 2000)

    time.sleep(0.1)

    cnt = 1000
    for i in range(cnt):
        try:
            topic, data = sub_socket.recv_multipart()
            print(f"Received: {data.decode('utf-8')}")
        except zmq.Again:
            ...
            # print("Timeout: No message received")

def test_control_sender_basic():
    """基本功能测试（可独立运行）"""
    ctx = zmq.Context()
    endpoint = f"ipc:///tmp/test_control_basic_{os.getpid()}"

    pub_socket = ctx.socket(zmq.PUB)
    pub_socket.bind(endpoint)

    sub_socket = ctx.socket(zmq.SUB)
    sub_socket.connect(endpoint)
    sub_socket.setsockopt_string(zmq.SUBSCRIBE, "control")
    sub_socket.setsockopt(zmq.RCVTIMEO, 2000)

    time.sleep(0.1)

    sender = ControlSenderThread(pub_socket)
    sender.start()

    try:
        # 发送测试消息
        test_data = {"command": "test", "value": 42, "timestamp": time.time()}
        sender.put_control(test_data)

        # 接收验证
        topic, data = sub_socket.recv_multipart()
        received = json.loads(data.decode("utf-8"))

        assert topic == b"control"
        assert received["command"] == "test"
        assert received["value"] == 42
        print("测试通过: 消息收发正常")
    finally:
        sender.stop()
        sub_socket.close()
        pub_socket.close()
        ctx.term()


if __name__ == "__main__":
    test_control_sender_basic()
    # test_only_sub()
    # test_only_sender()
    print("所有测试通过!")

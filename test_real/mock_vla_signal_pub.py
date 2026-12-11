#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Mock 发送 VLA 控制指令并监听反馈。

用法示例：
  python3 test_real/mock_vla_signal_pub.py --cmd start --biz-id b001 --model-id vla1 --wait-feedback
  python3 test_real/mock_vla_signal_pub.py --cmd stop  --biz-id b001 --model-id vla1
"""

from __future__ import annotations

import argparse
import json
import threading
from dataclasses import dataclass

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import String

VLA_CONTROL_TOPIC = "/phi/algo/vla/control"
VLA_FEEDBACK_TOPIC = "/phi/algo/vla/feedback"


@dataclass
class VlaMsg:
    cmd: str
    biz_id: str
    model_id: str

    def to_json(self) -> str:
        return json.dumps(
            {"cmd": self.cmd, "biz_id": self.biz_id, "model_id": self.model_id},
            ensure_ascii=False,
        )


class MockVlaClient(Node):
    def __init__(self) -> None:
        super().__init__("mock_vla_client")
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.pub = self.create_publisher(String, VLA_CONTROL_TOPIC, qos)
        self.sub = self.create_subscription(String, VLA_FEEDBACK_TOPIC, self._on_feedback, qos)
        self._feedback_event = threading.Event()
        self._last_feedback: str | None = None

    def _on_feedback(self, msg: String) -> None:
        self._last_feedback = msg.data
        self.get_logger().info(f"收到反馈: {msg.data}")
        self._feedback_event.set()

    def send(self, data: VlaMsg) -> None:
        m = String()
        m.data = data.to_json()
        self.pub.publish(m)
        self.get_logger().info(f"已发送控制: {m.data}")

    def wait_feedback(self, timeout_sec: float) -> bool:
        return self._feedback_event.wait(timeout=timeout_sec)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmd", choices=["start", "stop", "end"], default="start")
    parser.add_argument("--biz-id", default="mock_biz_001")
    parser.add_argument("--model-id", default="mock_model_v1")
    parser.add_argument("--wait-feedback", action="store_true", help="发送后等待 /phi/algo/vla/feedback")
    parser.add_argument("--timeout", type=float, default=180.0, help="等待反馈超时时间（秒）")
    args = parser.parse_args()

    rclpy.init()
    node = MockVlaClient()
    try:
        # 先 spin 一小段时间，确保 pub/sub 建好连接
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.05)

        node.send(VlaMsg(cmd=args.cmd, biz_id=args.biz_id, model_id=args.model_id))

        if args.wait_feedback:
            # 循环 spin，直到收到反馈或超时
            deadline = node.get_clock().now().nanoseconds / 1e9 + args.timeout
            while (node.get_clock().now().nanoseconds / 1e9) < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
                if node._feedback_event.is_set():
                    return 0
            node.get_logger().error("等待反馈超时")
            return 2
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())


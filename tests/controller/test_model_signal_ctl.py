#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""RosVlaSignalController 稳定性测试

通过真实 ROS pub/sub 循环 100 次发送 control 消息，
验证 callback 是否每次都能被触发，统计成功/失败/超时次数。

运行:
    cd /opt/project/robosim
    python -m pytest tests/controller/test_model_signal_ctl.py -v -s
"""

import json
import logging
import threading
import time
import uuid

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import String

from controller.model_signal_ctl import (
    RosVlaSignalController,
    VlaControlMessage,
    VlaCommand,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# 使用独立 topic 避免与生产环境冲突
TEST_CONTROL_TOPIC = "/test/algo/vla/control"
TEST_FEEDBACK_TOPIC = "/test/algo/vla/feedback"

# 与 RosVlaSignalController 相同的 QoS，保证兼容
TEST_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
)

# 每条消息等待回调的超时时间（秒）
CALLBACK_TIMEOUT = 15.0


class ControlPublisher(Node):
    """独立的 publisher 节点，用于向 controller 发送 control 消息"""

    def __init__(self):
        super().__init__("test_control_publisher")
        self._publisher = self.create_publisher(String, TEST_CONTROL_TOPIC, TEST_QOS)

    def publish_control(self, cmd: str, biz_id: str, model_id: str = "test_model"):
        msg = String()
        msg.data = json.dumps({"cmd": cmd, "biz_id": biz_id, "model_id": model_id})
        self._publisher.publish(msg)


def test_control_callback_stability():
    """发送 100 条 control 消息，验证 callback 全部触发"""

    # --- 初始化 ROS ---
    if not rclpy.ok():
        rclpy.init()

    # --- 创建 publisher 节点（publisher 不需要 spin）---
    pub_node = ControlPublisher()

    # --- 结果收集 ---
    received_ids: list[str] = []
    received_lock = threading.Lock()
    current_event = threading.Event()

    def on_control(msg: VlaControlMessage):
        """callback: 记录收到的 biz_id 并通知等待线程"""
        with received_lock:
            received_ids.append(msg.biz_id)
        # 模拟轻量处理，快速释放 processing 锁
        time.sleep(1)
        current_event.set()

    # --- 创建被测 controller ---
    controller = RosVlaSignalController(
        control_topic=TEST_CONTROL_TOPIC,
        feedback_topic=TEST_FEEDBACK_TOPIC,
        print_data=False,
    )
    controller.set_control_callback(on_control)
    controller.start()

    # 等待 DDS 发现（pub/sub 互相发现需要时间）
    time.sleep(1.0)

    # --- 循环测试 ---
    total = 1000
    success = 0
    timeout_count = 0
    failed_ids: list[str] = []

    logger.info(f"Starting stability test: {total} iterations")
    t_start = time.time()

    for i in range(total):
        biz_id = f"test_{i}_{uuid.uuid4().hex[:8]}"
        current_event.clear()

        # 发送消息
        pub_node.publish_control(cmd=VlaCommand.START, biz_id=biz_id)

        # 等待 callback 触发
        got = current_event.wait(timeout=CALLBACK_TIMEOUT)

        if got:
            success += 1
        else:
            timeout_count += 1
            failed_ids.append(biz_id)
            logger.warning(f"[{i}] TIMEOUT: biz_id={biz_id}")
            # 重置 processing 状态，防止后续全部被拒
            controller.reset_processing_state()

        if (i + 1) % 20 == 0:
            logger.info(f"Progress: {i + 1}/{total}, success={success}, timeout={timeout_count}")

    elapsed = time.time() - t_start

    # --- 打印报告 ---
    logger.info("=" * 60)
    logger.info(f"Stability Test Report")
    logger.info(f"  Total:    {total}")
    logger.info(f"  Success:  {success}")
    logger.info(f"  Timeout:  {timeout_count}")
    logger.info(f"  Duration: {elapsed:.2f}s")
    logger.info(f"  Avg:      {elapsed / total * 1000:.1f}ms per message")
    if failed_ids:
        logger.info(f"  Failed IDs: {failed_ids[:10]}{'...' if len(failed_ids) > 10 else ''}")
    logger.info("=" * 60)

    # --- 清理 ---
    controller.stop()
    pub_node.destroy_node()

    try:
        rclpy.shutdown()
    except Exception:
        pass

    # --- 断言 ---
    assert success == total, (
        f"Expected {total} callbacks, got {success}. "
        f"Timeout: {timeout_count}, failed_ids: {failed_ids[:5]}"
    )

    with received_lock:
        assert len(received_ids) == total, (
            f"Expected {total} received messages, got {len(received_ids)}"
        )


if __name__ == "__main__":
    test_control_callback_stability()

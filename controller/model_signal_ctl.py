#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""VLA 模型消息收发控制器

通过 ROS topic 控制 VLA 模型的启动/停止，并发布预测完成反馈。

Topics:
    - /phi/algo/vla/control (订阅): 接收控制命令 (start/stop/end)
    - /phi/algo/vla/feedback (发布): 发送预测完成反馈
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Callable
import logging

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import String

# 复用共享的 ROS 节点，避免多个 spin 线程冲突
from camera.ros_camera import _SharedRosNode
from rclpy.executors import MultiThreadedExecutor
from test_real.eval_v1 import RealEnvTester


logger = logging.getLogger(__name__)


# Topic 定义
VLA_CONTROL_TOPIC = "/phi/algo/vla/control"
VLA_FEEDBACK_TOPIC = "/phi/algo/vla/feedback"


class VlaCommand(str, Enum):
    """VLA 控制命令类型"""
    START = "start"
    STOP = "stop"
    END = "end"


@dataclass
class VlaControlMessage:
    """VLA 控制消息结构"""
    cmd: str
    biz_id: str
    model_id: str
    
    @classmethod
    def from_json(cls, json_str: str) -> "VlaControlMessage | None":
        """从 JSON 字符串解析控制消息
        
        Args:
            json_str: JSON 格式的控制消息
            
        Returns:
            VlaControlMessage 或 None (解析失败)
        """
        try:
            data = json.loads(json_str)
            return cls(
                cmd=data.get("cmd", ""),
                biz_id=data.get("biz_id", ""),
                model_id=data.get("model_id", "")
            )
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse VLA control message: {e}")
            return None
    
    def to_json(self) -> str:
        """转换为 JSON 字符串"""
        return json.dumps({
            "cmd": self.cmd,
            "biz_id": self.biz_id,
            "model_id": self.model_id
        })


@dataclass
class VlaFeedbackMessage:
    """VLA 反馈消息结构"""
    cmd: str
    biz_id: str
    model_id: str
    
    def to_json(self) -> str:
        """转换为 JSON 字符串"""
        return json.dumps({
            "cmd": self.cmd,
            "biz_id": self.biz_id,
            "model_id": self.model_id
        })
    
    @classmethod
    def create_end_feedback(cls, biz_id: str, model_id: str) -> "VlaFeedbackMessage":
        """创建预测完成反馈消息"""
        return cls(cmd="end", biz_id=biz_id, model_id=model_id)


# 控制命令回调函数类型
ControlCallback = Callable[[VlaControlMessage], None]


class RosVlaSignalController:
    """VLA 模型信号控制器
    
    通过 ROS topic 实现 VLA 模型的启动/停止控制和预测完成反馈。
    复用共享的 ROS 节点和 spin 线程，避免多个 spin 导致的冲突。
    
    Usage:
        controller = RosVlaSignalController()
        controller.set_control_callback(my_callback)  # 设置控制命令回调
        controller.start()
        
        # 预测完成后发送反馈
        controller.publish_feedback(biz_id="abc123", model_id="v1")
        
        controller.stop()
    """
    
    def __init__(
        self,
        control_topic: str = VLA_CONTROL_TOPIC,
        feedback_topic: str = VLA_FEEDBACK_TOPIC,
        print_data: bool = False
    ):
        """
        Args:
            control_topic: 控制命令 topic
            feedback_topic: 反馈消息 topic
            print_data: 是否打印接收到的数据
        """
        self._control_topic = control_topic
        self._feedback_topic = feedback_topic
        self._print_data_enabled = print_data
        
        # 数据存储
        self._last_control_msg: VlaControlMessage | None = None
        self._lock = threading.Lock()
        
        # 控制命令回调
        self._control_callback: ControlCallback | None = None
        
        # 消息处理状态：防止重入，正在处理时忽略新消息
        self._processing: bool = False
        self._processing_lock = threading.Lock()
        
        # 工作线程池：避免耗时回调阻塞 ROS spin 线程
        self._executor: ThreadPoolExecutor | None = None
        
        # 共享 ROS 节点和订阅/发布
        self._node: _SharedRosNode | None = None
        self._subscription = None
        self._publisher = None
        self._running: bool = False
        
        # QoS 配置: 确保消息可达和一致性
        # - RELIABLE: 保证消息传递，发送方会重试直到接收方确认
        # - TRANSIENT_LOCAL: 晚连接的订阅者可以收到之前发布的消息
        # - KEEP_LAST + depth=10: 保留最近10条消息，防止消息丢失
        self._qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
    
    def set_control_callback(self, callback: ControlCallback) -> None:
        """设置控制命令回调函数
        
        Args:
            callback: 接收 VlaControlMessage 的回调函数
        """
        self._control_callback = callback
    
    def start(self) -> None:
        """启动 ROS 订阅和发布 (复用共享节点)"""
        if self._running:
            logger.warning("RosVlaSignalController already running")
            return
        
        # 创建工作线程池（单线程，保证顺序执行）
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vla_ctl")
        
        # 获取共享 ROS 节点
        self._node = _SharedRosNode.acquire()
        
        # 订阅控制命令
        self._subscription = self._node.create_subscription(
            String,
            self._control_topic,
            self._control_callback_internal,
            self._qos_profile
        )
        
        # 创建反馈发布者
        self._publisher = self._node.create_publisher(
            String,
            self._feedback_topic,
            self._qos_profile
        )
        
        # 启动共享 spin 线程 (如果已启动则跳过)
        _SharedRosNode.start_spin()
        
        self._running = True
        logger.info("RosVlaSignalController started (using shared node)")
        logger.info(f"Subscribing to CONTROL_TOPIC: {self._control_topic}")
        logger.info(f"Publishing to FEEDBACK_TOPIC: {self._feedback_topic}")
    
    def stop(self) -> None:
        """停止订阅/发布并释放共享节点引用"""
        if not self._running:
            return
        
        self._running = False
        
        # 关闭工作线程池
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None
            logger.info("VLA control executor shutdown")
        
        # 销毁订阅和发布者
        if self._node is not None:
            if self._subscription is not None:
                try:
                    self._node.destroy_subscription(self._subscription)
                except Exception as e:
                    logger.warning(f"Failed to destroy subscription: {e}")
                self._subscription = None
            
            if self._publisher is not None:
                try:
                    self._node.destroy_publisher(self._publisher)
                except Exception as e:
                    logger.warning(f"Failed to destroy publisher: {e}")
                self._publisher = None
            
            # 释放共享节点引用
            _SharedRosNode.release()
            self._node = None
        
        logger.info("RosVlaSignalController stopped")
    
    def _control_callback_internal(self, msg: String) -> None:
        """控制命令回调 (内部使用)
        
        如果当前正在处理消息，新消息会被忽略。
        耗时处理会在单独的工作线程中执行，不阻塞 ROS spin 线程。
        """
        # 检查是否正在处理，防止重入
        with self._processing_lock:
            if self._processing:
                logger.warning(
                    f"[VLA_CONTROL] Ignored: still processing previous message, "
                    f"new msg={msg.data}"
                )
                return
            self._processing = True
        
        # 解析消息
        control_msg = VlaControlMessage.from_json(msg.data)
        if control_msg is None:
            logger.warning(f"Invalid control message received: {msg.data}")
            with self._processing_lock:
                self._processing = False
            return
        
        with self._lock:
            self._last_control_msg = control_msg
        
        if self._print_data_enabled:
            logger.info(
                f"[VLA_CONTROL] cmd={control_msg.cmd}, "
                f"biz_id={control_msg.biz_id}, model_id={control_msg.model_id}"
            )
        
        # 提交到工作线程执行，避免阻塞 ROS spin 线程
        if self._executor is not None and self._control_callback is not None:
            self._executor.submit(self._execute_callback, control_msg)
        else:
            # 没有回调，直接清除处理标志
            with self._processing_lock:
                self._processing = False
    
    def _execute_callback(self, control_msg: VlaControlMessage) -> None:
        """在工作线程中执行用户回调"""
        try:
            if self._control_callback is not None:
                self._control_callback(control_msg)
        except Exception as e:
            logger.error(f"Control callback error: {e}")
        finally:
            # 处理完成，清除标志
            with self._processing_lock:
                self._processing = False
    
    def publish_feedback(self, biz_id: str, model_id: str, cmd: str = "end") -> bool:
        """发布预测完成反馈
        
        Args:
            biz_id: 业务 ID
            model_id: 模型 ID
            cmd: 反馈命令，默认为 "end"
            
        Returns:
            是否发布成功
        """
        if not self._running or self._publisher is None:
            logger.warning("Cannot publish feedback: controller not running")
            return False
        
        feedback = VlaFeedbackMessage(cmd=cmd, biz_id=biz_id, model_id=model_id)
        msg = String()
        msg.data = feedback.to_json()
        
        try:
            self._publisher.publish(msg)
            logger.info(
                f"[VLA_FEEDBACK] Published: cmd={cmd}, "
                f"biz_id={biz_id}, model_id={model_id}"
            )
            return True
        except Exception as e:
            logger.error(f"Failed to publish feedback: {e}")
            return False
    
    def publish_end_feedback(self, biz_id: str, model_id: str) -> bool:
        """发布预测完成 (end) 反馈的便捷方法
        
        Args:
            biz_id: 业务 ID
            model_id: 模型 ID
            
        Returns:
            是否发布成功
        """
        return self.publish_feedback(biz_id=biz_id, model_id=model_id, cmd="end")
    
    def get_last_control_message(self) -> VlaControlMessage | None:
        """获取最近一次接收到的控制消息"""
        with self._lock:
            return self._last_control_msg
    
    def is_running(self) -> bool:
        """返回控制器是否正在运行"""
        return self._running
    
    def is_processing(self) -> bool:
        """返回是否正在处理控制消息"""
        with self._processing_lock:
            return self._processing
    
    def reset_processing_state(self) -> None:
        """重置处理状态 (用于异常恢复)"""
        with self._processing_lock:
            if self._processing:
                logger.warning("[VLA_CONTROL] Force reset processing state")
                self._processing = False



def model_signal_ctl():
    from test_real.eval_v1 import RealEnvTester
    tester = RealEnvTester()
    def on_control(msg: VlaControlMessage):
        # 拿，放模型
        logger.info(f"Received control: cmd={msg.cmd}, biz_id={msg.biz_id}, model_id={msg.model_id}")
        
        # 模拟收到 start 命令后进行预测，完成后发送 end 反馈
        if msg.cmd == VlaCommand.START:
            start = time.time()
            logger.info("Starting VLA model prediction...")
            tester.reset_status()
            tester.disable_recording()
            # 5. 运行25秒（10Hz采集数据）
            try:
                tester.run(duration=250)
                tester.clear_infer_state()
            finally:
                ...
                # 每轮都显式停止录制，确保帧落盘并清空状态
                # tester.stop_recording()
            
            controller.publish_end_feedback(biz_id=msg.biz_id, model_id=msg.model_id)
            end = time.time()
            logger.info(f"VLA model prediction completed in {end - start:.2f} seconds")
    
    controller = RosVlaSignalController(print_data=True)
    controller.set_control_callback(on_control)
    controller.start()
    
    logger.info("VLA Signal Controller started. Press Ctrl+C to exit.")
    logger.info(f"Listening on: {VLA_CONTROL_TOPIC}")
    logger.info(f"Publishing to: {VLA_FEEDBACK_TOPIC}")
    
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        controller.stop()
        rclpy.shutdown()
    

def test_mock_ctl():
    """测试入口"""
    def on_control(msg: VlaControlMessage):
        logger.info(f"Received control: cmd={msg.cmd}, biz_id={msg.biz_id}, model_id={msg.model_id}")
        
        # 模拟收到 start 命令后进行预测，完成后发送 end 反馈
        if msg.cmd == VlaCommand.START:
            logger.info("Starting VLA model prediction...")
            time.sleep(13.0)  # 模拟预测耗时
            controller.publish_end_feedback(biz_id=msg.biz_id, model_id=msg.model_id)
    
    controller = RosVlaSignalController(print_data=True)
    controller.set_control_callback(on_control)
    controller.start()
    
    logger.info("VLA Signal Controller started. Press Ctrl+C to exit.")
    logger.info(f"Listening on: {VLA_CONTROL_TOPIC}")
    logger.info(f"Publishing to: {VLA_FEEDBACK_TOPIC}")
    
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        controller.stop()
        rclpy.shutdown()


if __name__ == "__main__":
    # test_mock_ctl()
    model_signal_ctl()

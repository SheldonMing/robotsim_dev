#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""底盘与腰部状态订阅器：走 ROS 2 话题，而非 ZMQ。

为什么与其他状态走不同通道：底盘里程计和腰部位姿由机器人主控的 ROS 2 节点发布
（建图/定位模块 /rko_lio 提供里程计），手臂状态则由电机驱动板直接以 ZMQ 上报。
两者源头不同，因此订阅方式不同。

设计要点：
  * 复用进程内共享的 ROS 节点（_SharedRosNode），避免多处 rclpy.spin 争抢 executor。
  * QoS 设为 BEST_EFFORT + KEEP_LAST(1)：尽力而为传输、只保留最新一帧。
    控制回路关心的永远是「当前」状态，丢几帧旧数据比排队更合适。
"""

import math
import time
import threading
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, PoseStamped, TwistStamped
from loguru import logger

# 复用共享的 ROS 节点，避免多个 spin 线程冲突
from camera.ros_camera import _SharedRosNode

ODOM_TOPIC = "/rko_lio/odometry"   # 里程计：nav_msgs/Odometry，含位姿与速度
TORSO_TOPIC = "/phi/motion/torso"  # 腰部位姿：geometry_msgs/PoseStamped


def quat_to_yaw(q):
    """四元数 → 偏航角（yaw），单位为弧度。

    这是把四元数投影到平面上的标准公式，等价于取旋转矩阵 R 的
    atan2(R[1,0], R[0,0])。只保留绕 Z 轴的转角，roll / pitch 被丢弃——
    底盘只在地面平面内运动，因此只需要这一个自由度。
    """
    return math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))


class RosRobotBaseSubscriber:
    """机器人底盘和腰部数据获取类
    
    从ROS topic中订阅底盘里程计(Odometry)和腰部位姿(PoseStamped)数据
    复用共享的ROS节点和spin线程，避免多个 spin 导致的冲突
    """
    
    def __init__(self, odom_topic: str = ODOM_TOPIC, torso_topic: str = TORSO_TOPIC, print_data: bool = False):
        """
        Args:
            odom_topic: 底盘里程计topic
            torso_topic: 腰部位姿topic
            print_data: 是否打印数据 (20Hz)
        """
        self._odom_topic = odom_topic
        self._torso_topic = torso_topic
        self._print_data_enabled = print_data
        
        # 数据存储：回调线程写、业务线程读，因此需要 _lock 做互斥
        self._odom_data: Odometry | None = None
        self._torso_data: PoseStamped | None = None
        self._lock = threading.Lock()
        
        # 共享ROS节点和订阅
        self._node: _SharedRosNode | None = None
        self._subscriptions: list = []  # 保存句柄，stop 时逐个销毁
        self._running: bool = False
        
        # QoS配置: queue_size=1 确保获取最新消息
        # BEST_EFFORT    = 尽力而为，不重传（对标 UDP 语义），适合高频传感器流
        # KEEP_LAST(1)   = 队列深度 1，只保留最新一帧，旧帧直接覆盖
        self._qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1  # queue_size=1
        )
    
    def start(self) -> None:
        """启动ROS订阅 (复用共享节点)"""
        if self._running:
            logger.warning("RosRobotBaseSubscriber already running")
            return
        
        # 获取共享ROS节点
        self._node = _SharedRosNode.acquire()
        
        # 订阅底盘里程计数据
        odom_sub = self._node.create_subscription(
            Odometry,
            self._odom_topic,
            self._odom_callback,
            self._qos_profile
        )
        self._subscriptions.append(odom_sub)
        
        # 订阅腰部位姿数据
        torso_sub = self._node.create_subscription(
            PoseStamped,
            self._torso_topic,
            self._torso_callback,
            self._qos_profile
        )
        self._subscriptions.append(torso_sub)
        
        # 如果启用打印，创建定时器 (20Hz)
        if self._print_data_enabled:
            timer = self._node.create_timer(1.0 / 20.0, self._print_data)
            self._subscriptions.append(timer)
        
        # 启动共享spin线程 (如果已启动则跳过)
        _SharedRosNode.start_spin()
        
        self._running = True
        logger.info(f"RosRobotBaseSubscriber started (using shared node)")
        logger.info(f"Subscribing to ODOM_TOPIC: {self._odom_topic}")
        logger.info(f"Subscribing to TORSO_TOPIC: {self._torso_topic}")
    
    def stop(self) -> None:
        """停止订阅并释放共享节点引用。

        句柄可能是 Subscription 也可能是 Timer（打印定时器），
        因此销毁时先试 destroy_subscription，失败再试 destroy_timer。
        """
        if not self._running:
            return
        
        self._running = False
        
        # 销毁订阅
        if self._node is not None:
            for sub in self._subscriptions:
                try:
                    self._node.destroy_subscription(sub)
                except Exception:
                    try:
                        self._node.destroy_timer(sub)
                    except Exception:
                        pass
            self._subscriptions.clear()
            
            # 释放共享节点引用（引用计数归零时才真正释放）
            _SharedRosNode.release()
            self._node = None
        
        logger.info("RosRobotBaseSubscriber stopped")
    
    def _odom_callback(self, msg: Odometry) -> None:
        """底盘里程计数据回调（ROS executor 线程内执行）。

        直接整帧保存消息对象、不做解析：解析放到读取时做，
        回调越轻，越不容易拖慢 executor 影响其他订阅者。
        """
        with self._lock:
            self._odom_data = msg
    
    def _torso_callback(self, msg: PoseStamped) -> None:
        """腰部位姿数据回调。"""
        with self._lock:
            self._torso_data = msg
    
    def _print_data(self) -> None:
        """定时打印获取的数据 (20Hz)"""
        with self._lock:
            odom = self._odom_data
            torso = self._torso_data
        
        # 打印底盘数据
        if odom is not None:
            pos = odom.pose.pose.position
            ori = odom.pose.pose.orientation
            linear = odom.twist.twist.linear
            angular = odom.twist.twist.angular
            logger.info(
                f'[ODOM] pos: ({pos.x:.3f}, {pos.y:.3f}, {pos.z:.3f}) | '
                f'ori: ({ori.x:.3f}, {ori.y:.3f}, {ori.z:.3f}, {ori.w:.3f}) | '
                f'linear: ({linear.x:.3f}, {linear.y:.3f}, {linear.z:.3f}) | '
                f'angular: ({angular.x:.3f}, {angular.y:.3f}, {angular.z:.3f})'
            )
        else:
            logger.warning(f'[ODOM] No data received from {self._odom_topic}')
        
        # 打印腰部数据
        if torso is not None:
            pos = torso.pose.position
            ori = torso.pose.orientation
            logger.info(
                f'[TORSO] pos: ({pos.x:.3f}, {pos.y:.3f}, {pos.z:.3f}) | '
                f'ori: ({ori.x:.3f}, {ori.y:.3f}, {ori.z:.3f}, {ori.w:.3f})'
            )
        else:
            logger.warning(f'[TORSO] No data received from {self._torso_topic}')
    
    def get_odom_data(self) -> Odometry | None:
        """获取最新的底盘里程计数据"""
        with self._lock:
            return self._odom_data
    
    def get_torso_data(self) -> PoseStamped | None:
        """获取最新的腰部位姿数据"""
        with self._lock:
            return self._torso_data
    
    def get_all_data(self) -> list[float]:
        """获取底盘/腰部融合状态。

        Returns:
            [base_x, base_y, base_z, base_yaw, waist_height]

        字段说明与两个已知的命名/取值约定：
          * 索引 2（base_z）恒为 0.0：里程计只解算平面位姿，竖直方向不参与定位。
          * 索引 3 变量名叫 base_pitch，实际取的是 quat_to_yaw() 的偏航角。
            24 维协议表里该槽写作 base_pitch，两处命名不一致，以物理含义（yaw）为准。
          * waist_height 取腰部位姿的 z 分量，即腰部在世界系下的绝对高度。
        """
        with self._lock:
            odom = self._odom_data
            torso = self._torso_data

        # 启动初期可能尚未收到 ROS 消息，返回安全默认值避免上层流程崩溃。
        if odom is None:
            base_x = 0.0
            base_y = 0.0
            base_pitch = 0.0
        else:
            base_p = odom.pose.pose.position
            base_q = odom.pose.pose.orientation
            base_x = float(base_p.x)
            base_y = float(base_p.y)
            base_pitch = float(quat_to_yaw(base_q))

        waist_height = 0.0 if torso is None else float(torso.pose.position.z)
        return [base_x, base_y, 0.0, base_pitch, waist_height]
    
    def spin_once(self, timeout_sec: float = 0.01) -> None:
        """手动处理一次ROS消息（用于非线程模式）
        
        注意: 使用共享节点时不建议调用此方法，会与共享spin线程冲突
        因此这里只保留签名、不执行任何 spin，仅打印弃用告警。
        """
        logger.warning("spin_once is deprecated when using shared node, spin is handled by _SharedRosNode")


def main():
    """测试入口"""
    subscriber = RosRobotBaseSubscriber(print_data=True)
    subscriber.start()
    
    try:
        while True:
            time.sleep(1.0)
            data = subscriber.get_all_data()
            print(f'data: {data}')
    except KeyboardInterrupt:
        pass
    finally:
        subscriber.stop()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

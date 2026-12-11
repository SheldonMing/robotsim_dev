import zmq
import json
import time
import numpy as np
import threading
import logging
from typing import Dict, Any
import sys
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple
import logging
import queue
import pickle

logger = logging.getLogger(__name__)

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)
    
# TODO delete later
# ===================== 各功能线程类 =====================
class ModelMonitor:
    """
    模型监控器：负责与AI模型进行网络通信
    - 异步发送观测数据（obs）给模型
    - 异步接收模型返回的动作结果
    - 线程安全的消息队列和状态管理
    """
    def __init__(self, model_ip: str = "127.0.0.1", obs_port: int = 5560, action_port: int = 5561):
        """
        初始化模型监控器
        :param model_ip: 模型服务的IP地址
        :param obs_port: 发送观测的端口（PUSH）
        :param action_port: 接收动作的端口（SUB）
        """
        self.model_ip = model_ip
        self.obs_port = obs_port
        self.action_port = action_port
        
        # 状态控制
        self.running = False
        self.latest_action: Optional[Dict[str, Any]] = None  # 存储最新模型动作
        self.action_lock = threading.Lock()
        
        # ZMQ 上下文和套接字
        self.ctx = zmq.Context()
        self._init_sockets()
        
        # 工作线程
        self.send_thread: Optional[threading.Thread] = None
        self.recv_thread: Optional[threading.Thread] = None
        
        # 观测消息队列（线程安全）
        self.obs_queue = queue.Queue(maxsize=100)

    def _init_sockets(self):
        """初始化ZMQ套接字"""
        # 发送观测：PUSH 套接字（异步发送）
        self.obs_sock = self.ctx.socket(zmq.PUSH)
        self.obs_sock.connect(f"tcp://{self.model_ip}:{self.obs_port}")
        self.obs_sock.setsockopt(zmq.LINGER, 0)  # 关闭时立即释放
        
        # 接收动作：SUB 套接字（订阅模型输出）
        self.action_sock = self.ctx.socket(zmq.SUB)
        self.action_sock.connect(f"tcp://{self.model_ip}:{self.action_port}")
        self.action_sock.setsockopt_string(zmq.SUBSCRIBE, "")  # 订阅所有消息
        self.action_sock.setsockopt(zmq.CONFLATE, 1)  # 只保留最新消息
        self.action_sock.setsockopt(zmq.RCVTIMEO, 100)  # 接收超时100ms

    def start(self):
        """启动通信线程"""
        if self.running:
            logger.warning("ModelMonitor 已启动，无需重复启动")
            return
        
        self.running = True
        
        # 启动发送观测线程
        self.send_thread = threading.Thread(target=self._obs_send_loop, daemon=True)
        self.send_thread.start()
        
        # 启动接收动作线程
        self.recv_thread = threading.Thread(target=self._action_recv_loop, daemon=True)
        self.recv_thread.start()
        
        logger.info(f"ModelMonitor 已启动，连接模型 {self.model_ip}:{self.obs_port}/{self.action_port}")

    def stop(self):
        """停止通信线程并清理资源"""
        self.running = False
        
        # 等待线程结束
        if self.send_thread:
            self.send_thread.join(timeout=2.0)
        if self.recv_thread:
            self.recv_thread.join(timeout=2.0)
        
        # 关闭套接字
        self.obs_sock.close()
        self.action_sock.close()
        self.ctx.term()
        
        logger.info("ModelMonitor 已停止")

    def _obs_send_loop(self):
        """观测发送循环（独立线程）"""
        while self.running:
            try:
                # 非阻塞获取队列中的观测消息
                try:
                    obs_data = self.obs_queue.get_nowait()
                    # serializable_obs = {}
                    # for k, v in obs_data.items():
                    #     if isinstance(v, np.ndarray):
                    #         serializable_obs[k] = v.tolist()
                    #     else:
                    #         serializable_obs[k] = v
                except queue.Empty:
                    time.sleep(0.001)
                    continue
                
                payload = {
                    "type": "observation",
                    "data": obs_data,
                    "timestamp": time.time()
                }

                send_bytes = pickle.dumps(
                    payload,
                    protocol=pickle.HIGHEST_PROTOCOL
                )

                self.obs_sock.send(send_bytes, flags=zmq.NOBLOCK)
                logger.debug(f"发送观测数据到模型：{obs_data.keys()}")
                
            except Exception as e:
                logger.error(f"发送观测失败: {e}")
                time.sleep(0.01)

    def _action_recv_loop(self):
        """动作接收循环（独立线程）"""
        while self.running:
            try:
                # 接收模型返回的动作
                msg = self.action_sock.recv_string(flags=zmq.NOBLOCK)
                action_data = json.loads(msg)
                
                # 验证动作格式
                if action_data.get("type") == "action":
                    with self.action_lock:
                        self.latest_action = action_data.get("data", {})
                    # logger.info(f"接收模型动作：{latest_action.shape}")
                logger.warning(f"接收模型动作time: {time.time()}")
                
            except zmq.Again:
                time.sleep(0.001)
            except Exception as e:
                logger.error(f"接收动作失败: {e}")
                time.sleep(0.01)

    def send_observation(self, obs_data: Dict[str, Any]):
        """
        发送观测数据给模型（线程安全）
        :param obs_data: 观测数据字典，示例：
            {
                "image_color": [...],  # 可选，图像数据
                "arm_state": [...],    # 机械臂状态
                "timestamp": 1234567890.123
            }
        """
        if not self.running:
            logger.warning("ModelMonitor 未启动，丢弃观测数据")
            return
        
        try:
            # 添加到发送队列
            self.obs_queue.put(obs_data, timeout=0.1)
        except queue.Full:
            logger.warning("观测队列已满，丢弃当前观测")
        except Exception as e:
            logger.error(f"添加观测到队列失败: {e}")

    def get_latest_action(self) -> Optional[Dict[str, Any]]:
        """
        获取模型返回的最新动作（线程安全）
        :return: 模型动作字典，示例：
            {
                "pose_xyz": [0.1, 0.2, 0.3],
                "pose_quat": [1.0, 0.0, 0.0, 0.0],
                "gripper": 0.0
            }
        """
        with self.action_lock:
            if self.latest_action:
                res = self.latest_action.copy()
                self.latest_action = None
            else:
                res = None
            return res
            # return self.latest_action.copy() if self.latest_action else None
        
        
 
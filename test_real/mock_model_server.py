import zmq
import json
import time
import numpy as np
import threading
import logging
from typing import Dict, Any
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.network_utils import WebsocketClientPolicy
import pickle

# ===================== 日志配置 =====================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("MockModelServer")

# ===================== 常量配置 =====================
# 通信端口（需与客户端ModelMonitor对应）
OBS_LISTEN_PORT = 8849    # 接收观测的端口（PULL）
ACTION_PUB_PORT = 8850    # 发布动作的端口（PUB）
MODEL_DELAY = 0.3         # 模拟模型推理延迟（秒）
SERVER_IP = "127.0.0.1"     # 监听所有网卡

# 模拟动作配置
BASE_POSE_XYZ = [0.1, 0.0, 0.5]    # 基础位置
POSE_STEP = 0.01                   # 每步位置增量
QUATERNION = [1.0, 0.0, 0.0, 0.0] # 单位四元数（无旋转）

LEN_SEQUENCE = 32
SEND_OBS_TIME = 0
EVAL_TIME = 16 # LEN_SEQUENCE >= 2* EVAL_TIME

IS_TRAIN_DATA = False
DATA_PATH = "/opt/project/robosim/real_robot_data/replay_data_20260401_192146"

# ===================== JSON序列化辅助类 =====================
class NpEncoder(json.JSONEncoder):
    """用于序列化numpy数组的JSON编码器"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)

# ===================== Mock模型服务端类 =====================
class MockModelServer:
    def __init__(self):
        # 状态控制
        self.running = False
        self.current_step = 0
        self.latest_obs: Dict[str, Any] = None
        
        # ZMQ上下文和套接字
        self.ctx = zmq.Context()
        self._init_sockets()
        self.current_state = 0
        
        # 工作线程
        self.obs_recv_thread: threading.Thread = None
        self.action_pub_thread: threading.Thread = None
        
        # 动作队列（缓存待发布的动作）
        self.action_queue = []
        self.queue_lock = threading.Lock()
        
        if IS_TRAIN_DATA:
            self.train_data = [] 
            dataset = LeRobotDataset(repo_id='replay', root=DATA_PATH, video_backend='pyav')
            for i in range(350):
                # temp = dataset[i]

                # 先把每个字段转成 np.array（或 tensor）

                frame = {
                    "observation.images.image_color": np.zeros((1080, 1920, 3), dtype=np.uint8),
                    "observation.images.image_depth": np.zeros((1080, 1920), dtype=np.float32),
                    "observation.images.wrist_image_color": np.zeros((1080, 1920, 3), dtype=np.uint8),
                    "observation.images.wrist_image_depth": np.zeros((1080, 1920), dtype=np.float32),
                    "observation.state": np.zeros(28, dtype=np.float32),
                    "action": np.zeros(28, dtype=np.float32),
                    "control": np.zeros(28, dtype=np.float32),
                    "idx": i,
                    "task": "task_grab"
                }

                self.train_data.append(frame)
        else:
            self.policy = WebsocketClientPolicy(port=8765)

    def _init_sockets(self):
        """初始化ZMQ套接字"""
        # 接收观测：PULL 套接字（监听客户端推送的观测）
        self.obs_sock = self.ctx.socket(zmq.PULL)
        self.obs_sock.bind(f"tcp://{SERVER_IP}:{OBS_LISTEN_PORT}")
        self.obs_sock.setsockopt(zmq.RCVTIMEO, 100)  # 接收超时100ms
        
        # 发布动作：PUB 套接字（向客户端发布动作）
        self.action_sock = self.ctx.socket(zmq.PUB)
        self.action_sock.bind(f"tcp://{SERVER_IP}:{ACTION_PUB_PORT}")
        self.action_sock.setsockopt(zmq.LINGER, 0)

    def start(self):
        """启动模型服务端"""
        if self.running:
            logger.warning("MockModelServer 已启动，无需重复启动")
            return
        
        self.running = True
        logger.info(f"启动Mock模型服务端：")
        logger.info(f"  - 接收观测端口：tcp://{SERVER_IP}:{OBS_LISTEN_PORT}")
        logger.info(f"  - 发布动作端口：tcp://{SERVER_IP}:{ACTION_PUB_PORT}")
        logger.info(f"  - 模拟推理延迟：{MODEL_DELAY}秒")
        
        # 启动接收观测线程
        self.obs_recv_thread = threading.Thread(target=self._obs_recv_loop, daemon=True)
        self.obs_recv_thread.start()
        
        # 启动发布动作线程
        self.action_pub_thread = threading.Thread(target=self._action_pub_loop, daemon=True)
        self.action_pub_thread.start()

    def stop(self):
        """停止模型服务端"""
        self.running = False
        
        # 等待线程结束
        if self.obs_recv_thread:
            self.obs_recv_thread.join(timeout=2.0)
        if self.action_pub_thread:
            self.action_pub_thread.join(timeout=2.0)
        
        # 清理资源
        self.obs_sock.close()
        self.action_sock.close()
        self.ctx.term()
        
        logger.info("MockModelServer 已停止")

    def _obs_recv_loop(self):
        """接收观测数据的循环"""
        while self.running:
            try:
                # 接收客户端发送的观测数据
                msg = self.obs_sock.recv(flags=zmq.NOBLOCK)
                # obs_data = json.loads(msg)
                obs_data = pickle.loads(msg)
                print("recv:", time.time())
                # import ipdb; ipdb.set_trace();

                # 验证数据格式
                if obs_data.get("type") != "observation":
                    logger.warning(f"收到非观测数据：{obs_data.get('type')}")
                    continue
                
                # 解析观测数据
                self.latest_obs = obs_data.get("data", {})
                self.current_state = obs_data['data']['idx']
                print("current_state", self.current_state)
                self.current_step = self.latest_obs.get("step", self.current_step + 1)
                
                logger.info(f"\n收到观测（第{self.current_step}步）：")
                # logger.info(f"  - 机械臂状态：{self.latest_obs.get('observation.state')[:7]}")
                
                # 模拟模型推理：生成动作
                self._generate_action(self.latest_obs)
                
            except zmq.Again:
                time.sleep(0.001)
            except Exception as e:
                logger.error(f"接收观测失败：{e}")
                time.sleep(0.01)

    def _generate_action(self, obs):
        """模拟模型推理，生成动作"""
        
        start = time.time()
        if IS_TRAIN_DATA:
            # 模拟推理延迟
            time.sleep(MODEL_DELAY)
            action = np.array(self.train_data[self.current_state]['action'])
            current_idx = self.current_state

            # 初始化一个数组存放 sequence
            action_seq = np.zeros((LEN_SEQUENCE, 28), dtype=np.float32)
            print("action_seq", action_seq[0])
            for i in range(LEN_SEQUENCE):
                idx = current_idx + i
                # 假设 dataset 里每帧都有 'action'
                action_seq[i] = np.array(self.train_data[idx]['action'], dtype=np.float32)
            for i in range(32):
                action_seq[i, 7] = 0.01 * i
            action_data = {
                "action" : action_seq
            }
            end = time.time()
            print(end - start)
        else:
            # # 生成动作：沿X轴逐步移动
            start = time.time()
            print("obs_state:",obs['observation.state'])
            #  {"action": self.action_tensor.squeeze(0), "success_proba": success_proba}
            infer_result = self.policy.act(obs)
            # import ipdb; ipdb.set_trace();
            action = infer_result['action']
            success_proba = infer_result['success_proba']
            print(f'success_proba {success_proba}')
            # action = np.zeros((32, 24))
            # action[:, 0] = 0.01
            # action[:, 3] = 1
            end = time.time()
            print("compute time:", end -start)
            action_data = {
                "action": action,
                "success_proba": success_proba,
            }
            print("model_running")
        
        # 添加到动作队列
        with self.queue_lock:
            self.action_queue.append(action_data)
        
        logger.info(f"生成动作（第{self.current_step}步）：")
        # logger.info(f"  - 目标位置：{pose_xyz}")
        # logger.info(f"  - 旋转四元数：{QUATERNION}")

    def _action_pub_loop(self):
        """发布动作的循环"""
        while self.running:
            try:
                # 检查动作队列
                with self.queue_lock:
                    if not self.action_queue:
                        time.sleep(0.001)
                        continue
                    # 取出最新的动作（只保留最新的）
                    action_data = self.action_queue.pop(-1)
                    self.action_queue.clear()  # 清空旧动作
                
                # 构建发布消息
                send_msg = json.dumps({
                    "type": "action",
                    "data": action_data,
                    "timestamp": time.time()
                }, cls=NpEncoder)
                
                # 发布动作（非阻塞）
                # print(action_data['action'][0])
                print("send:", time.time())
                print('send_msg', send_msg)
                self.action_sock.send_string(send_msg, flags=zmq.NOBLOCK)
                logger.info(f"发布动作：{action_data['action'].shape}")
                
            except Exception as e:
                logger.error(f"发布动作失败：{e}")
                time.sleep(0.01)

# ===================== 运行入口 =====================
if __name__ == "__main__":
    # 创建并启动Mock模型服务端
    server = MockModelServer()
    
    try:
        server.start()
        
        # 保持服务端运行
        logger.info("\nMock模型服务端已就绪，按 Ctrl+C 停止...")
        while True:
            time.sleep(1.0)
    
    except KeyboardInterrupt:
        logger.info("\n接收到停止信号，正在关闭服务端...")
        server.stop()
        logger.info("Mock模型服务端已关闭")

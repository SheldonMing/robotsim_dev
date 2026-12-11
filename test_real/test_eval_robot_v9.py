import copy
try:
    import mujoco  # type: ignore
except ModuleNotFoundError:
    mujoco = None  # Mujoco 在本脚本中仅用于可选渲染
import numpy as np
import time
import zmq
import threading
import queue
import json
import cv2
try:
    from tqdm import tqdm
except ModuleNotFoundError:
    # tqdm 仅用于进度条；缺失时退化为普通迭代
    def tqdm(iterable, *args, **kwargs):  # type: ignore
        return iterable
from datetime import datetime
try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ModuleNotFoundError:
    LeRobotDataset = None  # type: ignore
from scipy.spatial.transform import Rotation as R, Slerp
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from teleop.ros_camera_manager import RosCameraManager
import os
import logging
import pickle
import matplotlib.pyplot as plt
from pathlib import Path
try:
    import xrobotoolkit_sdk as xrt  # type: ignore
except ModuleNotFoundError:
    # 没有 XR 设备/SDK 时，把按钮都视为未按下（用于后台批量跑）。
    class _XrtStub:
        @staticmethod
        def init() -> None:
            return

        @staticmethod
        def get_A_button() -> bool:
            return False

        @staticmethod
        def get_B_button() -> bool:
            return False

        @staticmethod
        def get_X_button() -> bool:
            return False

        @staticmethod
        def get_Y_button() -> bool:
            return False

    xrt = _XrtStub()  # type: ignore

# ===================== 日志配置 =====================
LOG_DIR = "./logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"eval_robot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
    ]
)
logger = logging.getLogger(__name__)

# ===================== 常量定义 =====================
# 路径配置
XML_PATH = "assets/arm_0128_mink/nscene.xml"
URDF_PATH = "assets/arm_0128_mink/narm.xml"
SIM_XML_PATH = "/home/nvidia/Documents/ZED/sim/assets/arm_inverse_1211/arm.xml"
ROOT_DATA_DIR = "./real_data"
REPLAY_DATA_DIR = "/home/nvidia/Documents/ZED/sim/real_data/data_20260113_184014"

# 网络配置
ZMQ_CONTROL_PORT = 8848
ZMQ_STATE_IP = "192.168.200.20"
ZMQ_STATE_PORT = 5555
ZMQ_ACTION_PORT = 5558
BASE_ZMQ_PORT = 4081
SEND_FPS = 10
ZMQ_TIMEOUT = 5000

MODEL_IP = "127.0.0.1"  # 替换为你的模型IP
MODEL_OBS_PORT = 8849               # 发送观测的端口
MODEL_ACTION_PORT = 8850             # 接收动作的端口

# 控制参数
CONTROL_FREQUENCY = 10
RECORD_FREQUENCY = 10  # 30Hz落盘
DURATION_TIME = 600
RECORD_INTERVAL = 1.0 / RECORD_FREQUENCY
IK_POSITION_COST = 0.5
IK_ORIENTATION_COST = 0.1
IK_LM_DAMPING = 0.5
TRACKER_ALPHA = 1.0
MEGER_WEIGHT = 1 # 1new 0old
NOSUM = True
WAIT_FLAG = True

ORBBEC_ZMQ_ADDR = "tcp://127.0.0.1:5301"

# 与 teleop.RosCameraManager 一致：ROS2 sensor_msgs/CompressedImage。设环境变量 EVAL_USE_ROS_CAMERAS=1 时
# 不再初始化 ZED / RealSense ZMQ / Orbbec ZMQ，改由下方 topic 取图并填入原 observation 键。
USE_ROS_CAMERAS = os.environ.get("EVAL_USE_ROS_CAMERAS", "0").strip().lower() in ("1", "true", "yes")


def _eval_ros_camera_manager_config():
    from teleop.ros_camera_manager import RosCameraManagerConfig

    def _t(key: str, default: str) -> str:
        return os.environ.get(key, default).strip()

    return RosCameraManagerConfig(
        head_color_topic=_t("EVAL_ROS_TOPIC_HEAD_COLOR", "/head_cam/color/image_raw/compressed"),
        head_depth_topic=_t("EVAL_ROS_TOPIC_HEAD_DEPTH", "/head_cam/depth/image_raw/compressedDepth"),
        left_arm_color_topic=_t("EVAL_ROS_TOPIC_LEFT_ARM_COLOR", "/left_arm/color/image_raw/compressed"),
        right_arm_color_topic=_t("EVAL_ROS_TOPIC_RIGHT_ARM_COLOR", "/right_arm/color/image_raw/compressed"),
        right_arm_depth_topic=_t(
            "EVAL_ROS_TOPIC_RIGHT_ARM_DEPTH", "/right_arm/depth/image_raw/compressedDepth"
        ),
        left_arm_depth_topic=_t(
            "EVAL_ROS_TOPIC_LEFT_ARM_DEPTH", "/left_arm/depth/image_raw/compressedDepth"
        ),
    )


# 坐标系变换矩阵
R_CHANGE = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
R_CHANGE2 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])

# model
LEN_SEQUENCE = 32
SEND_OBS_TIME = 0
EVAL_TIME = 16  # LEN_SEQUENCE >= 2* EVAL_TIME

# 模型观测窗口长度：一次送入 n_obs 帧
N_OBS = 1  # 可按需修改，表示“前看的数量”

# test args
IS_TRAIN_DATA = False
IS_6D_POSE = True
DATA_PATH = "/home/nvidia/Documents/ZED/sim/real_robot_data/data_merge72pick"
DATA_PATH = "/home/nvidia/Documents/ZED/sim/real_robot_data/merged_huanshou_base"
DATA_PATH = "/home/nvidia/Documents/ZED/sim/real_robot_data/pick_sofa_32"
# DATA_PATH = "/home/nvidia/Documents/ZED/sim/real_robot_data/pick_apple_30_base_noops"
TARGET_CONTROL_CURRENT = np.array([-1.0476e-06, -3.8138e-01,  4.5667e-01,  7.0711e-01,  7.0711e-01,
         1.2073e-17,  3.0000e-06, -5.0000e-01,  0.0000e+00,  0.0000e+00,
         0.0000e+00,  1.0000e+00,  0.0000e+00,  0.0000e+00,  0.0000e+00,
         0.0000e+00])

# TARGET_CONTROL_CURRENT = np.array([0, 0, 0,  1,  0,
#          0,  0, -5.0000e-01,  0.0000e+00,  0.0000e+00,
#          0.0000e+00,  1.0000e+00,  0.0000e+00,  0.0000e+00,  0.0000e+00,
#          0.0000e+00])

# ===================== 导入依赖模块 =====================
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IK.mink_IK import MinkIKKinematics
from utils.xr_rel import *
try:
    from utils.network_utils import WebsocketClientPolicy  # type: ignore
except ModuleNotFoundError:
    WebsocketClientPolicy = None  # type: ignore
# utils.data_saver 延迟导入（避免导入阶段缺少 tqdm/lerobot 导致直接挂掉）
from utils.camera.realsense import (
    list_realsense_devices,
    realsense_send_loop,
    MultiRealsenseSubscriber
)
from utils.camera.zed import ZEDSubscriber
from utils.orbbec import OrbbecZmqCamera
from state_subscriber import ArmStateSubscriber
from utils.action_delta import (
    compute_arm_action, 
    apply_arm_action_to_state, 
    build_target_control_sequence, 
    build_robot_target_control_sequence, 
    build_robot_target_control_sequence_nosum,
    compute_action,
    apply_action_to_state,
    rot6d2origin,
    origin2rot6d,
    rot6d2origin_batch,
    find_nearest_point_in_chunk,
    rot6d2origin,
)
from utils.camera.realsense import (
    resize_pad_square,
    list_realsense_devices,
    realsense_send_loop,
    MultiRealsenseSubscriber,
    BASE_ZMQ_PORT,
    SEND_FPS
)

# ===================== 线程安全的数据共享类 =====================
class SharedData:
    """线程安全的数据共享容器，用于各线程间数据交换"""
    def __init__(self):
        # 相机数据
        self.camera_data = {
            "orbbec_color": None,
            "orbbec_depth": None,
            "realsense_color": None,
            "realsense_depth": None,
            "head_color": None,
            "head_depth": None,
        }
        # 状态数据
        self.state_data = {
            "arm_state": np.zeros(24),
            "timestamp": 0.0
        }
        # 控制指令队列（sequence指令）
        self.control_queue = queue.Queue(maxsize=1000)
        # 记录每条控制所属的“当前预测序列中的第几帧”索引
        self.control_index_queue = queue.Queue(maxsize=1000)
        # 控制状态
        self.control_state = {
            "pre_control": np.zeros(24),
            "current_control": np.zeros(24),
            "current_action": np.zeros(24),
            "current_index": -1,  # 当前下发控制在该次预测序列中的帧索引
        }
        # 抓手数据
        self.gripper_data = None
        # 运行控制
        self.running = True
        self.recording = False
        # 锁
        self.camera_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.control_lock = threading.Lock()
        self.gripper_lock = threading.Lock()

    def update_camera_data(self, data: Dict):
        """更新相机数据（线程安全）"""
        with self.camera_lock:
            self.camera_data.update(data)

    def get_camera_data(self) -> Dict:
        """获取相机数据（线程安全）"""
        with self.camera_lock:
            return self.camera_data.copy()

    def update_state_data(self, data: Dict):
        """更新状态数据（线程安全）"""
        with self.state_lock:
            self.state_data.update(data)

    def get_state_data(self) -> Dict:
        """获取状态数据（线程安全）"""
        with self.state_lock:
            return self.state_data.copy()

    def update_control_state(self, data: Dict):
        """更新控制状态（线程安全）"""
        with self.control_lock:
            self.control_state.update(data)

    def get_control_state(self) -> Dict:
        """获取控制状态（线程安全）"""
        with self.control_lock:
            return self.control_state.copy()

    def update_gripper_data(self, data: Dict):
        """更新抓手数据（线程安全）"""
        with self.gripper_lock:
            self.gripper_data = data

    def get_gripper_data(self) -> Optional[Dict]:
        """获取最新抓手数据（立即返回，不阻塞）"""
        with self.gripper_lock:
            return self.gripper_data.copy() if isinstance(self.gripper_data, dict) else self.gripper_data

    def add_control_sequence(self, sequence, indices: Optional[np.ndarray] = None):
        """
        添加控制指令序列到队列
        sequence: (N, D) 数组或可迭代，每一项是一个 control 向量
        indices:  (N,) 数组，可选，表示该控制在本次预测中的帧编号；若为 None，则使用 -1
        """
        sequence = np.asarray(sequence)
        if indices is None:
            indices = -np.ones(sequence.shape[0], dtype=int)
        for cmd, idx in zip(sequence, indices):
            try:
                self.control_queue.put(cmd, timeout=0.1)
                self.control_index_queue.put(int(idx), timeout=0.1)
            except queue.Full:
                logger.warning("控制指令队列已满，丢弃部分指令")

    def get_next_control_cmd(self) -> Optional[Dict]:
        """获取下一个控制指令（非阻塞）"""
        try:
            return self.control_queue.get_nowait()
        except queue.Empty:
            return None

    def get_next_control_index(self) -> int:
        """获取下一个控制指令对应的预测帧索引（非阻塞）；若不存在则返回 -1"""
        try:
            return self.control_index_queue.get_nowait()
        except queue.Empty:
            return -1

    def clear_control_queue(self):
        """清空控制指令队列"""
        with self.control_lock:
            try:
                while True:
                    self.control_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                while True:
                    self.control_index_queue.get_nowait()
            except queue.Empty:
                pass

    def get_pending_controls_array(self) -> np.ndarray:
        """
        获取当前队列中尚未发送的 control 向量快照，按 FIFO 顺序返回为 (N, D) 数组。
        不会破坏队列顺序。
        """
        with self.control_lock:
            items = []
            idx_items = []
            try:
                while True:
                    cmd = self.control_queue.get_nowait()
                    items.append(cmd)
            except queue.Empty:
                pass

            # 将元素按原顺序放回队列
            for cmd in items:
                self.control_queue.put(cmd)

            if not items:
                return np.empty((0, 0), dtype=np.float32)

            return np.stack(items, axis=0)

    def stop(self):
        """停止所有线程"""
        self.running = False
        self.recording = False

# ===================== 轨迹记录与可视化工具 =====================
class TrajectoryRecorder:
    """轨迹记录器：保存target_control_sequence、old/new action序列"""
    def __init__(self, save_dir: str = "./trajectory_records"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.trajectory_history = []  # 存储所有target_control_sequence
        self.sequence_history = []    # 存储每次的old/new/merged序列

    def record_target_sequence(self, control_seq: np.ndarray, step: int):
        """记录target_control_sequence
        Args:
            control_seq: (N,16) 控制序列数组
            step: 当前主循环步数
        """
        record = {
            "step": step,
            "timestamp": time.time(),
            "sequence": control_seq.copy(),
            "shape": control_seq.shape
        }
        self.trajectory_history.append(record)
        logger.info(f"记录轨迹序列: step={step}, shape={control_seq.shape}")

    def record_sequence_pair(self, old_seq: np.ndarray, new_seq: np.ndarray, merged_seq: np.ndarray, step: int):
        """记录old/new/merged序列用于对比
        Args:
            old_seq: 旧动作序列 (N,16)
            new_seq: 新模型输出序列 (N,16)
            merged_seq: 融合后的序列 (N,16)
            step: 当前主循环步数
        """
        record = {
            "step": step,
            "timestamp": time.time(),
            "old_sequence": old_seq.copy(),
            "new_sequence": new_seq.copy(),
            "merged_sequence": merged_seq.copy(),
            "shape": old_seq.shape
        }
        self.sequence_history.append(record)
        # logger.info(f"记录序列对比: step={step}, shape={old_seq.shape}")

    def save_all_records(self):
        """保存所有记录到pkl文件（便于后续分析）"""
        save_path = self.save_dir / f"trajectory_records_{self.timestamp}.pkl"
        data = {
            "trajectory_history": self.trajectory_history,
            "sequence_history": self.sequence_history,
            "timestamp": self.timestamp
        }
        with open(save_path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"所有轨迹记录已保存到: {save_path}")

    def plot_3d_trajectory(self, save_fig: bool = True):
        """绘制3D轨迹对比图（仅展示位置x/y/z）"""
        if not self.trajectory_history:
            logger.warning("无轨迹数据，无法绘制3D图")
            return

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        colors = plt.cm.rainbow(np.linspace(0, 1, len(self.trajectory_history)))

        # 绘制所有target轨迹
        for i, record in enumerate(self.trajectory_history):
            seq = record["sequence"]
            pos = seq[:, :3]  # 提取x/y/z位置
            ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], 
                    color=colors[i], label=f"Step {record['step']}", linewidth=2)

        ax.set_xlabel("X (m)", fontsize=12)
        ax.set_ylabel("Y (m)", fontsize=12)
        ax.set_zlabel("Z (m)", fontsize=12)
        ax.set_title(f"3D Trajectory History (Total: {len(self.trajectory_history)})", fontsize=14)
        ax.legend()
        plt.tight_layout()

        if save_fig:
            fig_path = self.save_dir / f"3d_trajectory_{self.timestamp}.png"
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            logger.info(f"3D轨迹图已保存到: {fig_path}")
        # plt.show()

    def plot_sequence_comparison(self, sequence_idx: int = -1, save_fig: bool = True):
        """绘制old/new/merged序列的位置对比图
        Args:
            sequence_idx: 要对比的序列索引，默认-1表示最新一次
        """
        if not self.sequence_history:
            logger.warning("无序列对比数据")
            return
        if sequence_idx >= len(self.sequence_history):
            logger.error(f"序列索引超出范围，最大索引: {len(self.sequence_history)-1}")
            return

        record = self.sequence_history[sequence_idx]
        old_pos = record["old_sequence"][:, :3]
        new_pos = record["new_sequence"][:, :3]
        merged_pos = record["merged_sequence"][:, :3]
        steps = np.arange(len(old_pos))

        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        axes[0].plot(steps, old_pos[:, 0], label="Old", color="blue", marker=".")
        axes[0].plot(steps, new_pos[:, 0], label="New", color="red", marker=".")
        axes[0].plot(steps, merged_pos[:, 0], label="Merged", color="green", marker=".")
        axes[0].set_ylabel("X (m)")
        axes[0].set_title(f"Sequence Comparison (Step {record['step']}) - X Axis")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(steps, old_pos[:, 1], label="Old", color="blue", marker=".")
        axes[1].plot(steps, new_pos[:, 1], label="New", color="red", marker=".")
        axes[1].plot(steps, merged_pos[:, 1], label="Merged", color="green", marker=".")
        axes[1].set_ylabel("Y (m)")
        axes[1].set_title("Y Axis")
        axes[1].grid(True)

        axes[2].plot(steps, old_pos[:, 2], label="Old", color="blue", marker=".")
        axes[2].plot(steps, new_pos[:, 2], label="New", color="red", marker=".")
        axes[2].plot(steps, merged_pos[:, 2], label="Merged", color="green", marker=".")
        axes[2].set_xlabel("Sequence Step")
        axes[2].set_ylabel("Z (m)")
        axes[2].set_title("Z Axis")
        axes[2].grid(True)

        plt.tight_layout()
        if save_fig:
            fig_path = self.save_dir / f"sequence_comparison_step_{record['step']}_{self.timestamp}.png"
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            logger.info(f"序列对比图已保存到: {fig_path}")
        # plt.show()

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
                
                
                # 序列化并发送（JSON格式）
                # send_data = json.dumps({
                #     "type": "observation",
                #     "data": obs_data,
                #     "timestamp": time.time()
                # }, cls=NpEncoder)
                
                # self.obs_sock.send_string(send_data, flags=zmq.NOBLOCK)
                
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
                        latest_action = np.array(self.latest_action)
                    logger.info(f"接收模型动作：{latest_action.shape}")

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
        
class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)


class GripperMonitorThread(threading.Thread):
    """抓手监控线程 - 独立运行，持续监听 9966 端口"""
    def __init__(self, shared_data: SharedData, port: int = 9966):
        super().__init__(daemon=True)
        self.shared_data = shared_data
        self.port = port
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.PULL)
        # 独立端口监听抓手状态
        self.sock.bind(f"tcp://*:{self.port}")

    def run(self):
        logger.info(f"抓手监控线程已启动，监听端口 {self.port}")
        gripper_data = {"right": 0, "left": 0}
        while self.shared_data.running:
            try:
                # 阻塞等待最新抓手数据，收到后立即更新共享数据
                recv_dict = self.sock.recv_json()
                if recv_dict['id'] == "right":
                    gripper_data["right"] = recv_dict['pos']
                elif recv_dict['id'] == "left":
                    gripper_data["left"] = recv_dict['pos']
                self.shared_data.update_gripper_data(gripper_data)
            except Exception as e:
                logger.error(f"抓手线程异常: {e}")
                time.sleep(0.01)
            # 轻微的睡眠，避免线程长时间占满 CPU
            time.sleep(0.001)

    def stop(self):
        """停止线程并释放资源"""
        try:
            self.sock.close(0)
        finally:
            self.ctx.term()


class CameraMonitorThread(threading.Thread):
    """相机监控线程 - 独立运行，持续更新相机数据"""
    def __init__(self, shared_data: SharedData, serial_port_map: Dict[str, int]):
        super().__init__(daemon=True)
        self.shared_data = shared_data
        self.serial_port_map = serial_port_map
        # 初始化相机订阅器
        self.sub = MultiRealsenseSubscriber(serial_port_map)

    def run(self):
        logger.info("相机监控线程已启动")
        while self.shared_data.running:
            try:
                # 获取最新相机帧
                all_frames = self.sub.get_latest()
                camera_data = {}
                
                for serial, (color, depth) in all_frames.items():
                    port = self.serial_port_map[serial]
                    if port == 4081:
                        camera_data["orbbec_color"] = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
                        camera_data["orbbec_depth"] = depth
                    elif port == 4082:
                        camera_data["realsense_color"] = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
                        camera_data["realsense_depth"] = depth
                
                # 更新共享数据
                self.shared_data.update_camera_data(camera_data)
                time.sleep(0.001)  # 减少CPU占用
                
            except Exception as e:
                logger.error(f"相机线程异常: {e}")
                time.sleep(0.01)


class RosCameraMonitorThread(threading.Thread):
    """ROS2 相机线程：与 teleop.RosCameraManager 相同 topic 布局，写入 SharedData 供 _step 使用。"""

    def __init__(self, shared_data: SharedData, ros_mgr: "RosCameraManager"):
        super().__init__(daemon=True)
        self.shared_data = shared_data
        self.ros_mgr = ros_mgr

    def run(self) -> None:
        self.ros_mgr.connect()
        logger.info("ROS 相机监控线程已启动（CompressedImage）")
        while self.shared_data.running:
            try:
                imgs = self.ros_mgr.get_images()
                camera_data: Dict[str, Any] = {}
                if (c := imgs.get("right_arm_color_image")) is not None:
                    camera_data["orbbec_color"] = c
                if (c := imgs.get("left_arm_color_image")) is not None:
                    camera_data["realsense_color"] = c
                if (d := imgs.get("right_arm_depth_image")) is not None:
                    camera_data["orbbec_depth"] = d
                if (d := imgs.get("left_arm_depth_image")) is not None:
                    camera_data["realsense_depth"] = d
                if (h := imgs.get("head_color_image")) is not None:
                    camera_data["head_color"] = h
                if (h := imgs.get("head_depth_image")) is not None:
                    camera_data["head_depth"] = h
                if camera_data:
                    self.shared_data.update_camera_data(camera_data)
                time.sleep(0.001)
            except Exception as e:
                logger.error(f"ROS 相机线程异常: {e}")
                time.sleep(0.01)


class StateReceiverThread(threading.Thread):
    """状态接收线程 - 独立运行，持续获取机械臂状态"""
    def __init__(self, shared_data: SharedData, kinematics: MinkIKKinematics):
        super().__init__(daemon=True)
        self.shared_data = shared_data
        self.kinematics = kinematics
        # 初始化关节状态订阅
        self.state_sub = ArmStateSubscriber(
            transport="ipc",
            right_port=5555,
            left_port=5565,
        )
        self.state_sub.start()

        # self.ctx = zmq.Context()
        # self.gripper_sub = self.ctx.socket(zmq.PULL)
        # self.gripper_sub.bind("tcp://*:9966")

    def get_state(self, state_dual_arm, kinematics):
        state = np.zeros(24)
        state[19] = state[11] = 1
        if state_dual_arm[0] is not None:
            fk_matrix = kinematics.forward_kinematics(state_dual_arm[0]['positions'][:6])
            fk_position, fk_quaternion = kinematics.matrix_to_quaternion(fk_matrix)
            state[8:15] = np.concatenate([fk_position, fk_quaternion])
        if state_dual_arm[1] is not None:
            fk_matrix = kinematics.forward_kinematics(state_dual_arm[1]['positions'][:6])
            fk_position, fk_quaternion = kinematics.matrix_to_quaternion(fk_matrix)
            state[16:23] = np.concatenate([fk_position, fk_quaternion])

        # state[6:8] = state_dual_arm[1]['positions'][6:8]
        if len(state_dual_arm[1]['positions']) > 8:
            state[6:8] = state_dual_arm[1]['positions'][7:9]

        # 接收线程中抓手状
        # start = time.time()
        # gripper_data = self.shared_data.get_gripper_data()
        # end = time.time()
        # print(f"time: {end - start}")
        state[15] = state_dual_arm[0]['positions'][6]
        state[23] = state_dual_arm[1]['positions'][6]
        
        # print(state[6:8]
        return state

    def run(self):
        logger.info("状态接收线程已启动")
        while self.shared_data.running:
            try:
                # 接收状态数据
                state_dual_arm = self.state_sub.get_latest()

                state = self.get_state(state_dual_arm, self.kinematics)
                
                # 更新共享数据
                self.shared_data.update_state_data({
                    "arm_state": state,
                    "timestamp": time.time()
                })
                
            except zmq.Again:
                time.sleep(0.001)
            except Exception as e:
                logger.error(f"状态线程异常: {e}")
                time.sleep(0.01)
            # 轻微的睡眠，避免线程长时间占满 CPU
            time.sleep(0.001)

    def stop(self):
        """停止线程并释放资源"""
        try:
            self.state_sub.stop()
        except Exception as e:
            logger.error(f"停止状态接收线程时异常: {e}")

class ControlSenderThread(threading.Thread):
    """控制发送线程 - 独立运行，发送control指令序列"""
    def __init__(self, shared_data: SharedData, kinematics: MinkIKKinematics):
        super().__init__(daemon=True)
        self.shared_data = shared_data
        self.kinematics = kinematics
        # 初始化ZMQ
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.PUB)
        self.sock.bind(f"tcp://0.0.0.0:{ZMQ_CONTROL_PORT}")
        self.sock.bind(f"ipc:///tmp/teleop_8848")
        # 初始化控制状态
        self.pre_control = np.zeros(16)
        self.pre_control[3] = self.pre_control[11] = 1.0

        try:
            time.sleep(0.5)
            # 发送开始标识
            start_message = {"command": "start"}
            self.sock.send_multipart([
                        b"control",
                        json.dumps(start_message).encode('utf-8')
                    ], flags=zmq.NOBLOCK)
            start_message = {"command": "back_zero"}
            self.sock.send_multipart([
                        b"control",
                        json.dumps(start_message).encode('utf-8')
                    ], flags=zmq.NOBLOCK)
            time.sleep(2)
            dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/merged_huanshou_base'
            # dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_merge72pick'
            # dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260203_190204_20'
            dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/pick_apple_30_base'
            dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/pick_apple42_10hz_base'
            if LeRobotDataset is not None:
                dataset = LeRobotDataset(
                    repo_id='replay',
                    root=dataset_path,
                    video_backend='pyav',
                    episodes=[0],
                )
                control = rot6d2origin(dataset[0]['observation.state'])
            else:
                # 没有 lerobot 依赖时，用全零 control 做启动占位
                control = np.zeros(24, dtype=np.float64)
            # control = np.array([
            #     0.0677, -0.0173, 0.0, 0.0574, 
            #     0.7011, -0.0051, -0.1, 0.5, 
            #     0, -0.3814, 0.4567, 0.7071, 0.7071, 1.2073e-17, 3e-06, 0.0, 
            #     -1.0476e-06, -0.3814, 0.4567, 0.7071, 0.7071, 1.2073e-17, 3e-06, 0.0])
            start_message = {"command": "together", "data": control.tolist(), "grab": 1, "timestamp": time.time()}
            self.sock.send_multipart([b"control", json.dumps(start_message).encode('utf-8')], flags=zmq.NOBLOCK)
            print("发送控制指令")
            time.sleep(2)
        except:
            ...

    def run(self):
        logger.info("控制发送线程已启动")
        
        while self.shared_data.running:
            # 遥操作暂停逻辑：按下 Y 键时清空队列并暂停下发
            try:
                if xrt.get_Y_button():
                    self.shared_data.clear_control_queue()
                    time.sleep(0.05)
                    continue
            except Exception as e:
                logger.error(f"读取遥操作按键状态失败: {e}")

            # 获取下一个控制指令及其在预测序列中的帧索引
            control_cmd = self.shared_data.get_next_control_cmd()
            control_idx = self.shared_data.get_next_control_index()
            
            if control_cmd is not None and len(control_cmd) > 0:
                try:
                    # 无论来源是模型预测还是遥操作介入，统一固定腰部控制
                    control_cmd = np.asarray(control_cmd, dtype=np.float64).copy()
                    if control_cmd.shape[0] > 7:
                        control_cmd[6] = 0.0
                        control_cmd[7] = 0.8

                    # 构造并发送控制消息
                    print(f"control_cmd: {control_cmd[15]}")
                    message = {
                        'command': 'body_ctl',
                        'data': control_cmd.tolist(),
                        'grab': 1,
                        'timestamp': time.time(),
                    }
                    
                    # 发送消息
                    self.sock.send_multipart([
                        b"control",
                        json.dumps(message).encode('utf-8')
                    ], flags=zmq.NOBLOCK)

                    # 计算action并更新控制状态
                    current_control = np.zeros(24)
                    current_control = control_cmd
                    # action = compute_arm_action(current_control, self.pre_control)
                    
                    # 更新共享状态
                    self.shared_data.update_control_state({
                        "pre_control": self.pre_control,
                        "current_control": current_control,
                        "current_action": np.zeros(24),
                        "current_index": control_idx,
                    })
                    
                    self.pre_control = current_control.copy()
                    
                except Exception as e:
                    logger.error(f"发送控制指令失败: {e}")
            
            time.sleep(1/CONTROL_FREQUENCY)  # 控制发送频率

    def stop(self):
        """停止线程并释放资源"""
        self.sock.close()
        self.ctx.term()

# ===================== 核心测试类 =====================
class RealEnvTester:
    """
    真实环境测试类
    - 启动相机/状态/控制三个独立线程
    - 以30Hz频率整合数据并写入frames
    - 支持发送control指令序列
    """
    def __init__(self):
        # 1. 初始化共享数据容器
        self.shared_data = SharedData()
        self.target_action_sequence = None
        # 保存每次的 target_control_sequence[:EVAL_TIME, :]，最后写入 CSV
        self.target_control_sequence_saved = []
        # 初始化轨迹记录器
        self.trajectory_recorder = TrajectoryRecorder()
        self.left_gripper_flag = False
        self.right_gripper_flag = False
        
        # 2. 初始化运动学求解器
        self.kinematics = MinkIKKinematics(
            urdf_path=URDF_PATH,
            xml_path=XML_PATH,
            base_link="base_link",
            ee_link="link6",
            ee_site="attachment_site",
            position_cost=IK_POSITION_COST,
            orientation_cost=IK_ORIENTATION_COST,
            lm_damping=IK_LM_DAMPING,
        )

        self.use_ros_cameras = USE_ROS_CAMERAS
        if self.use_ros_cameras:
            from teleop.ros_camera_manager import RosCameraManager

            self._ros_camera_manager = RosCameraManager(_eval_ros_camera_manager_config())
            self.zed_sub = None
            logger.info(
                "EVAL_USE_ROS_CAMERAS=1：经 ROS2 CompressedImage 取图（与 teleop RosCameraManager 一致）；"
                "可用环境变量 EVAL_ROS_TOPIC_* 覆盖 topic。"
            )
        else:
            self._ros_camera_manager = None
            self.zed_sub = ZEDSubscriber(fps=30)

        if IS_TRAIN_DATA:
            self.train_data = []
            if LeRobotDataset is None:
                logger.warning("IS_TRAIN_DATA=1 但缺少 lerobot 依赖：train_data 将为空。")
            else:
                self.dataset = LeRobotDataset(repo_id='replay', root=DATA_PATH, video_backend='pyav', episodes=[15])
                for i in tqdm(range(min(DURATION_TIME, len(self.dataset)))):
                    if i % EVAL_TIME != 0:
                        # 这里原逻辑会 append `frame`，但 frame 在当前作用域未定义；
                        # 保守处理：跳过非采样帧。
                        continue

                    temp = self.dataset[i]

                # 先把每个字段转成 np.array（或 tensor）
                frame = {
                    "observation.images.head_right": np.array(temp['observation.images.head_right']),
                    "observation.images.head_left": np.array(temp['observation.images.head_left']),
                    "observation.images.hand_right": np.array(temp['observation.images.hand_right']),
                    "observation.images.hand_left": np.array(temp['observation.images.hand_left']),
                    "observation.state": np.array(temp['observation.state']),
                    # "action": np.array(temp['action']),
                    "control": np.array(temp['control']),
                    "idx": i,
                    "task": "task_grab"
                }

                self.train_data.append(frame)

        self.current_step = 0
        self.target_control_current = TARGET_CONTROL_CURRENT

        # 观测历史，用于拼接成 (n_obs, C, H, W) / (n_obs, D)
        self.obs_history = []
        
        # 3. 初始化相机
        self.serial_port_map, self.camera_threads = self._init_cameras()
        
        # 4. 初始化数据保存器（延迟到开始录制时）
        self.data_saver = None
        self.dataset_save_path = None
        self.model_monitor = ModelMonitor(
            model_ip=MODEL_IP,  # 替换为你的模型IP
            obs_port=MODEL_OBS_PORT,               # 发送观测的端口
            action_port=MODEL_ACTION_PORT             # 接收动作的端口
        )
        self.model_monitor.start()  # 启动模型通信
        
        # 5. 初始化线程
        self.frames = []
        self.threads = {}
        self._init_threads()

    def _init_cameras(self) -> Tuple[Dict[str, int], List[threading.Thread]]:
        """初始化相机设备（ROS 模式下跳过 RealSense ZMQ）"""
        if self.use_ros_cameras:
            logger.info("ROS 模式：不启动 RealSense ZMQ 发送线程")
            return {}, []
        # 列出所有可用相机
        camera_serials = list_realsense_devices()
        if not camera_serials:
            logger.error("未检测到RealSense相机！")
            raise RuntimeError("相机初始化失败")
        
        # 分配端口
        serial_port_map = {serial: BASE_ZMQ_PORT + idx for idx, serial in enumerate(camera_serials)}
        
        # 启动相机发送线程
        camera_threads = []
        for serial, port in serial_port_map.items():
            t = threading.Thread(
                target=realsense_send_loop,
                args=(serial, port, SEND_FPS),
                daemon=True
            )
            t.start()
            camera_threads.append(t)
        
        # 等待线程启动
        time.sleep(1)
        return serial_port_map, camera_threads

    def _init_data_saver(self):
        """初始化数据保存器"""
        # 延迟导入：避免在“仅预测”时因 lerobot/tqdm 缺失直接导致后台进程退出
        from utils.data_saver import DataSaver, LIBERO_FEATURES_6D

        os.makedirs(ROOT_DATA_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dataset_save_path = os.path.join(ROOT_DATA_DIR, f"test_data_{timestamp}")
        features = copy.deepcopy(LIBERO_FEATURES_6D)
        # 新增 Orbbec 256x256 彩色图一张
        features["observation.images.orbbec"] = {
            "dtype": "video",
            "shape": (256, 256, 3),
            "names": ["height", "width", "rgb"],
            "fps": 30,
            "info": {
                "video.height": 256,
                "video.width": 256,
                "video.codec": "av1",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": 30,
                "video.channels": 3,
                "has_audio": False,
            },
        }
        self.data_saver = DataSaver(dataset_path=self.dataset_save_path, features=features)

    def _init_threads(self):
        """初始化所有工作线程"""
        if self.use_ros_cameras:
            assert self._ros_camera_manager is not None
            self.threads["camera"] = RosCameraMonitorThread(
                self.shared_data, self._ros_camera_manager
            )
            self.orbbec_cam = None
        else:
            self.threads["camera"] = CameraMonitorThread(self.shared_data, self.serial_port_map)
            self.orbbec_cam = OrbbecZmqCamera(ORBBEC_ZMQ_ADDR)
            self.orbbec_cam.start()

        # 状态接收线程
        self.threads["state"] = StateReceiverThread(self.shared_data, self.kinematics)

        # 控制发送线程
        self.threads["control"] = ControlSenderThread(self.shared_data, self.kinematics)

        # 抓手监控线程（监听 tcp://*:9966，持续更新 SharedData.gripper_data）
        self.threads["gripper"] = GripperMonitorThread(self.shared_data, port=9966)
        
        # 启动所有线程
        for name, thread in self.threads.items():
            thread.start()
            logger.info(f"{name}线程已启动")
        
        # 等待线程初始化完成
        time.sleep(5)
        
    def resample_cartesian_pose(pos, quat, target_len):
        """
        笛卡尔空间位姿轨迹重采样（位置 + 四元数）
        
        pos:  (N,3)
        quat: (N,4)  [x,y,z,w]
        target_len: int
        
        return:
            pos_new:  (T,3)
            quat_new: (T,4)
        """
        pos = np.asarray(pos)
        quat = np.asarray(quat)

        N = pos.shape[0]
        assert quat.shape[0] == N

        # ====== 时间轴 ======
        t_old = np.linspace(0.0, 1.0, N)
        t_new = np.linspace(0.0, 1.0, target_len)

        # ====== position: 线性插值 ======
        pos_new = np.zeros((target_len, 3))
        for d in range(3):
            pos_new[:, d] = np.interp(t_new, t_old, pos[:, d])

        # ====== quaternion: SLERP ======
        rot = R.from_quat(quat)  # [x,y,z,w]
        slerp = R.slerp(t_old, rot)
        rot_new = slerp(t_new)
        quat_new = rot_new.as_quat()

        return pos_new, quat_new

    def majority_gripper_value(self, values):
        """
        values: 1D array, range [-0.5, 0.5]
        return: -0.5 / 0.0 / 0.5
        """
        values = np.asarray(values)

        pos_cnt = np.sum(values > 0.5)
        neg_cnt = np.sum(values < 0.5)
        total = values.size

        if pos_cnt >= total / 2:
            return 1
        elif neg_cnt >= total / 2:
            return 0
        else:
            return 0.0

    def transform_gripper(self, seq):
        res = seq.copy()
        right_gripper_vals = seq[:,15]
        left_gripper_vals = seq[:,23]

        # if self.left_gripper_flag and left_gripper_vals[0] < 0.5 and not np.any(left_gripper_vals > 0.5):
        #     res[:, 23] = 1
        # if not self.left_gripper_flag and left_gripper_vals[0] > 0.5 and not np.any(left_gripper_vals < 0.5):
        #     res[:, 23] = 0
        # if self.right_gripper_flag and right_gripper_vals[0] < 0.5 and not np.any(right_gripper_vals > 0.5):
        #     res[:, 15] = 1
        # if not self.right_gripper_flag and right_gripper_vals[0] > 0.5 and not np.any(right_gripper_vals < 0.5):
        #     res[:, 15] = 0
        
        # if right_gripper_vals[-1] > 0.5:
        #     self.right_gripper_flag = True
        # if right_gripper_vals[-1] < 0.5:
        #     self.right_gripper_flag = False
        # if left_gripper_vals[-1] > 0.5:
        #     self.left_gripper_flag = True
        # if left_gripper_vals[-1] < 0.5:
        #     self.left_gripper_flag = False

        # right_gripper_value = self.majority_gripper_value(right_gripper_vals)
        # left_gripper_value = self.majority_gripper_value(left_gripper_vals)
        # res[:, 15] = right_gripper_value
        # res[:, 23] = left_gripper_value

        return res
    
    def blend_pose_sequences(self, seq1, seq2, weight, pos):
        """
        seq1, seq2: (N, 24)  [base, waist, head, right_arm, left_arm]
        weight: 0~1
        pos: seq1 开始融合的位置
        """
        out = seq1.copy()
        res = seq2.copy()

        len1 = len(seq1)
        len2 = len(seq2)
        max_len = min(len1 - pos, len2)
        print(f"max_len: {max_len}")

        right_grip_vals = np.concatenate([
            seq1[pos:pos + max_len, 15],
            seq2[:max_len, 15]
        ])
        # print("right_grip_vals",right_grip_vals)

        right_grip_value = self.majority_gripper_value(right_grip_vals)

        left_grip_vals = np.concatenate([
            seq1[pos:pos + max_len, 23],
            seq2[:max_len, 23]
        ])

        left_grip_value = self.majority_gripper_value(left_grip_vals)

        for i in range(max_len):
            idx1 = pos + i

            # ---- xyz 线性融合 ----
            p1 = seq1[idx1, 8:11]
            p2 = seq2[i, 8:11]
            out[idx1, 8:11] = (1 - weight) * p1 + weight * p2
            res[i, 8:11] = (1 - weight) * p1 + weight * p2

            p1 = seq1[idx1, 16:19]
            p2 = seq2[i, 16:19]
            out[idx1, 16:19] = (1 - weight) * p1 + weight * p2
            res[i, 16:19] = (1 - weight) * p1 + weight * p2

            # ---- quaternion SLERP ----
            q1_right = seq1[idx1, 11:15]   # xyzw
            q2_right = seq2[i, 11:15]
            q1_left = seq1[idx1, 19:23]   # xyzw
            q2_left = seq2[i, 19:23]

            key_rots_right = R.from_quat([q1_right, q2_right], scalar_first=False)
            key_rots_left = R.from_quat([q1_left, q2_left], scalar_first=False)
            slerp_right = Slerp([0, 1], key_rots_right)
            slerp_left = Slerp([0, 1], key_rots_left)
            # format is xyzw, should change to w,x,y,z
            q_blend_right = slerp_right([weight])[0].as_quat()
            q_blend_left = slerp_left([weight])[0].as_quat()
            
            # q_blend_right = [q_blend_right[3], q_blend_right[0], q_blend_right[1], q_blend_right[2]]
            # q_blend_left = [q_blend_left[3], q_blend_left[0], q_blend_left[1], q_blend_left[2]]

            out[idx1, 11:15] = q_blend_right
            res[i, 11:15] = q_blend_right
            out[idx1, 19:23] = q_blend_left
            res[i, 19:23] = q_blend_left
            
            out[idx1, 15] = right_grip_value
            res[i, 15] = right_grip_value
            out[idx1, 23] = left_grip_value
            res[i, 23] = left_grip_value

        return res

    def send_control_sequence(self, sequence: List[Dict], start_idx: int = 0):
        """
        发送控制指令序列
        :param sequence: control指令列表，每个指令格式：
            {
                "pose_xyz": [x, y, z],
                "pose_quat": [w, x, y, z],
                "gripper": 0.0,
                "grab": 0.0
            }
        """
        logger.info(f"发送控制序列，共{len(sequence)}条指令")
        # 为该批控制生成在“本次预测序列”中的帧索引
        N = len(sequence)
        indices = np.arange(start_idx, start_idx + N, dtype=int)
        self.shared_data.add_control_sequence(sequence, indices=indices)

    @staticmethod
    def _depth_vis_to_rgb(d: Optional[np.ndarray]) -> np.ndarray:
        if d is None:
            return np.zeros((256, 256, 3), dtype=np.uint8)
        d = resize_pad_square(d, 256)
        if d.ndim == 2:
            return cv2.cvtColor(d, cv2.COLOR_GRAY2RGB)
        return cv2.cvtColor(d, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _model_hand_array(img: Optional[np.ndarray]) -> np.ndarray:
        if img is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        return img

    def _pack_visual_obs(self, camera_data: Dict[str, Any], *, for_train: bool) -> Dict[str, Any]:
        z = np.zeros((256, 256, 3), dtype=np.uint8)
        if self.use_ros_cameras:
            hc = camera_data.get("head_color")
            hd = camera_data.get("head_depth")
            if hc is not None:
                head_right = cv2.cvtColor(resize_pad_square(hc, 256), cv2.COLOR_BGR2RGB)
                head_left = head_right.copy()
            else:
                head_right = head_left = z
            head_depth_rgb = self._depth_vis_to_rgb(hd) if hd is not None else z.copy()
            hand_right = camera_data.get("orbbec_color")
            hand_left = camera_data.get("realsense_color")
            hand_right_depth = camera_data.get("orbbec_depth")
            hand_left_depth = camera_data.get("realsense_depth")
            if hand_right is None:
                orbbec_rgb_256 = z.copy()
            else:
                orbbec_rgb_256 = cv2.cvtColor(resize_pad_square(hand_right, 256), cv2.COLOR_BGR2RGB)
            return {
                "head_right": head_right,
                "head_left": head_left,
                "head_depth_rgb": head_depth_rgb,
                "orbbec_rgb_256": orbbec_rgb_256,
                "hand_right": hand_right,
                "hand_left": hand_left,
                "hand_right_depth": hand_right_depth,
                "hand_left_depth": hand_left_depth,
            }

        zed_frame = self.zed_sub.get_latest()
        head_right = cv2.cvtColor(resize_pad_square(zed_frame["right"], 256), cv2.COLOR_BGR2RGB)
        head_left = cv2.cvtColor(resize_pad_square(zed_frame["left"], 256), cv2.COLOR_BGR2RGB)
        head_depth = resize_pad_square(zed_frame["depth"], 256)
        head_depth_rgb = cv2.cvtColor(head_depth, cv2.COLOR_GRAY2RGB)
        hand_right = camera_data.get("orbbec_color")
        hand_left = camera_data.get("realsense_color")
        hand_right_depth = camera_data.get("orbbec_depth")
        hand_left_depth = camera_data.get("realsense_depth")
        if for_train:
            if hand_right is None:
                orbbec_rgb_256 = z.copy()
            else:
                orbbec_rgb_256 = cv2.cvtColor(resize_pad_square(hand_right, 256), cv2.COLOR_BGR2RGB)
        else:
            orbbec_frame = self.orbbec_cam.get_latest_frame()
            if orbbec_frame is None:
                orbbec_rgb_256 = z.copy()
            else:
                orbbec_rgb_256 = cv2.cvtColor(resize_pad_square(orbbec_frame, 256), cv2.COLOR_BGR2RGB)
        return {
            "head_right": head_right,
            "head_left": head_left,
            "head_depth_rgb": head_depth_rgb,
            "orbbec_rgb_256": orbbec_rgb_256,
            "hand_right": hand_right,
            "hand_left": hand_left,
            "hand_right_depth": hand_right_depth,
            "hand_left_depth": hand_left_depth,
        }

    def _step(self) -> Dict:
        """
        主步进函数 - 30Hz调用，整合所有线程数据并返回frame
        :return: libero格式的frame数据
        """
        # 1. 获取各线程数据
        camera_data = self.shared_data.get_camera_data()
        state_data = self.shared_data.get_state_data()
        control_state = self.shared_data.get_control_state()

        state_data["arm_state"] = origin2rot6d(state_data["arm_state"])
        control_state["current_control"] = origin2rot6d(control_state["current_control"])
        control_state["current_action"] = origin2rot6d(control_state["current_action"])

        # 2. 构造frame数据（兼容libero_feature格式）
        vis = self._pack_visual_obs(camera_data, for_train=IS_TRAIN_DATA)
        head_right = vis["head_right"]
        head_left = vis["head_left"]
        head_depth_rgb = vis["head_depth_rgb"]
        orbbec_rgb_256 = vis["orbbec_rgb_256"]
        hand_right = vis["hand_right"]
        hand_left = vis["hand_left"]

        if IS_TRAIN_DATA:
            frame = self.train_data[self.current_step]
            state_data["arm_state"][0] = int(self.current_step)
            record_frame = {
                "observation.images.head_right": head_right,
                "observation.images.head_left": head_left,
                "observation.images.head_depth": head_depth_rgb,
                "observation.images.hand_right": camera_data.get("orbbec_color"),
                "observation.images.hand_left": camera_data.get("realsense_color"),
                "observation.images.hand_right_depth": camera_data.get("orbbec_depth"),
                "observation.images.hand_left_depth": camera_data.get("realsense_depth"),
                "observation.images.orbbec": orbbec_rgb_256,
                "observation.state": np.array(state_data["arm_state"], dtype=np.float64),
                "action": np.array(control_state["current_action"], dtype=np.float64),
                "control": np.array(control_state["current_control"], dtype=np.float64),
                "control_origin": np.array(control_state["current_control"], dtype=np.float64),
                "is_success": np.array([0], dtype=np.float64),
                "is_teleop": np.array([0], dtype=np.float64),
                "task": int(control_state.get("current_index", -1)),
            }
        else:
            record_frame = {
                "observation.images.head_right": head_right,
                "observation.images.head_left": head_left,
                "observation.images.head_depth": head_depth_rgb,
                "observation.images.hand_right": camera_data.get("orbbec_color"),
                "observation.images.hand_left": camera_data.get("realsense_color"),
                "observation.images.hand_right_depth": camera_data.get("orbbec_depth"),
                "observation.images.hand_left_depth": camera_data.get("realsense_depth"),
                "observation.images.orbbec": orbbec_rgb_256,
                "observation.state": np.array(state_data["arm_state"], dtype=np.float64),
                "action": np.array(control_state["current_action"], dtype=np.float64),
                "control": np.array(control_state["current_control"], dtype=np.float64),
                "control_origin": np.array(control_state["current_control"], dtype=np.float64),
                "is_success": np.array([0], dtype=np.float64),
                "is_teleop": np.array([0], dtype=np.float64),
                "task": int(control_state.get("current_index", -1)),
            }

            hr_m = self._model_hand_array(hand_right)
            hl_m = self._model_hand_array(hand_left)
            single_obs = {
                "observation.images.head_right": np.array(
                    (head_right / 256).transpose(2, 0, 1), dtype=np.float32
                ),
                "observation.images.head_left": np.array(
                    (head_left / 256).transpose(2, 0, 1), dtype=np.float32
                ),
                "observation.images.hand_right": (
                    np.array(hr_m, dtype=np.float32) / 256
                ).transpose(2, 0, 1),
                "observation.images.hand_left": (
                    np.array(hl_m, dtype=np.float32) / 256
                ).transpose(2, 0, 1),
                "observation.images.orbbec": (
                    np.array(orbbec_rgb_256, dtype=np.float32) / 256
                ).transpose(2, 0, 1),
                "observation.state": np.array(state_data["arm_state"], dtype=np.float32),
            }

            # 更新观测历史
            self.obs_history.append(single_obs)
            if len(self.obs_history) > N_OBS:
                self.obs_history.pop(0)

            # 不足 N_OBS 帧时，用最早一帧进行前向填充
            if len(self.obs_history) == 0:
                history = [single_obs]
            else:
                history = list(self.obs_history)
            while len(history) < N_OBS:
                history.insert(0, history[0])

            # 按时间维度堆叠成 (N_OBS, C, H, W) / (N_OBS, D)
            def stack_key(key):
                if N_OBS == 1:
                    # n_obs=1 时不额外增加时间维度：保持 (C,H,W)/(D)
                    return np.asarray(history[-1][key], dtype=np.float32)
                return np.stack([h[key] for h in history], axis=0).astype(np.float32)

            frame = {
                "observation.images.head_right": stack_key("observation.images.head_right"),
                "observation.images.head_left": stack_key("observation.images.head_left"),
                "observation.images.hand_right": stack_key("observation.images.hand_right"),
                "observation.images.hand_left": stack_key("observation.images.hand_left"),
                "observation.images.orbbec": stack_key("observation.images.orbbec"),
                "observation.state": stack_key("observation.state"),  # (N_OBS, D)
                "idx": self.current_step,
                "task": "task_grab",
            }

        # 3. 添加到frames（如果正在录制）
        if self.shared_data.recording:
            if not self.pause_flag:
                self.frames.append(record_frame)
            else:
                if xrt.get_A_button():
                    self.frames.append(record_frame)

        if not self.pause_flag:
            self.current_step += 1
        # logger.info(f"frame size {len(self.frames)}")
        return frame

    def start_recording(self):
        """开始录制数据"""
        if self.data_saver is None:
            self._init_data_saver()
        self.shared_data.recording = True
        self.frames = []
        logger.info("开始录制数据")

    def stop_recording(self):
        """停止录制并保存数据"""
        self.shared_data.recording = False
        logger.info(f"停止录制，共采集{len(self.frames)}帧数据")
        
        if self.data_saver is None:
            logger.error("data_saver 未初始化，跳过保存。")
            self.frames = []
            return

        # 保存数据
        if self.frames:
            for idx, frame in enumerate(tqdm(self.frames, desc="保存数据")):
                # 直接使用录制时的 current_control（真实已下发的控制），
                # 并在这里转换为 28D rot6d 表示。如果该帧没有下发控制，则为全零。
                if "control_origin" in frame:
                    origin_control = np.asarray(frame["control_origin"], dtype=np.float64)
                elif "control" in frame:
                    origin_control = np.asarray(frame["control"], dtype=np.float64)
                else:
                    origin_control = np.zeros(24, dtype=np.float64)

                # control_vec_28 = origin2rot6d(origin_control)
                # frame["control"] = np.asarray(control_vec_28, dtype=np.float64)
                self.data_saver.add_frame(frame)
            self.data_saver.save_episode()
            logger.info(f"数据已保存到: {self.dataset_save_path}")
        self.frames = []

    def run(
        self,
        duration: float = None,
        *,
        pause_requests_event: Optional[threading.Event] = None,
        stop_prediction_event: Optional[threading.Event] = None,
        start_recording_event: Optional[threading.Event] = None,
    ):
        """
        运行主循环
        :param duration: 运行时长（秒），None则一直运行
        """
        logger.info("启动主测试循环（30Hz）")
        start_time = time.time()
        start = time.time()
        self.target_control_current = None
        waiting_for_action = False
        new_action_sequence = None
        run_cnt = 1
        self.pause_flag = False
        self.first_grip_flag = True
        self.control_sequence_saved = []
        self.left_gripper = 0
        self.right_gripper = 0

        pause_requests_event = pause_requests_event or threading.Event()
        stop_prediction_event = stop_prediction_event or threading.Event()
        start_recording_event = start_recording_event or threading.Event()
        recording_started = False

        def latest_obs_state(obs_state: np.ndarray) -> np.ndarray:
            """n_obs 场景下统一取最后一帧状态，单帧输入则原样返回。"""
            obs_state = np.asarray(obs_state)
            return obs_state[-1] if obs_state.ndim >= 2 else obs_state
        
        while self.shared_data.running:
            loop_start = time.time()
            if start_recording_event.is_set() and not recording_started:
                self.start_recording()
                recording_started = True
            if xrt.get_Y_button():
                self.pause_flag = True
            # 非介入模式下，按 B 结束预测循环，交给外层执行保存流程
            if (not self.pause_flag) and xrt.get_X_button():
                logger.info("检测到 B 键，结束预测并准备保存数据")
                break
            
            # 执行步进
            frame = self._step()
            # print(f"observation.state: {frame['observation.state'][8]}")
            if self.target_control_current is None:
                self.target_control_current = latest_obs_state(frame['observation.state']).copy()
            
            # 如果暂停，则等待A键继续运行，并且接入摇操
            if self.pause_flag:
                if xrt.get_B_button():
                    # 退出遥操作介入：清理介入期残留控制，切回模型预测闭环
                    self.shared_data.clear_control_queue()
                    self.pause_flag = False
                    self.first_grip_flag = True
                    self.base_target_control_current = None
                    self.base_target_state_current = None
                    waiting_for_action = False  # 下一轮立即重新发 obs 请求预测
                    continue
                if xrt.get_A_button():
                    if self.first_grip_flag:
                        self.first_grip_flag = False
                        self.base_target_control_current = get_action(self.kinematics)[1]
                        base_state = frame['observation.state']
                        if IS_6D_POSE:
                            base_state = rot6d2origin(base_state)
                        self.base_target_state_current = latest_obs_state(base_state)
                    start = time.time()
                    control = get_action(self.kinematics)[1]
                    end = time.time()
                    print(f"time: {end - start}")
                    control_delta = compute_action(control, self.base_target_control_current)
                    control_target = apply_action_to_state(self.base_target_state_current, control_delta)
                    print(f"control_target: {control_target}")
                    self.shared_data.control_queue.put(control_target)
                else:
                    self.first_grip_flag = True

                elapsed = time.time() - loop_start
                if elapsed < RECORD_INTERVAL:
                    time.sleep(RECORD_INTERVAL - elapsed)
                else:
                    logger.warning(f"主循环超时: {elapsed:.3f}s")
                continue

            # ===== 动态时间预测：结果一到就发下一帧 =====
            if not waiting_for_action:
                # 还没有在等待模型结果，则用当前 obs 触发一次预测
                if stop_prediction_event.is_set() or pause_requests_event.is_set():
                    # 暂停/停止时不再向模型请求新预测
                    waiting_for_action = True
                else:
                    self.model_monitor.send_observation(frame)
                    self.eval_obs_state = frame['observation.state']
                    print(f"eval_obs_state: {self.eval_obs_state}")
                    if IS_6D_POSE:
                        self.eval_obs_state = rot6d2origin(self.eval_obs_state)
                    waiting_for_action = True
                    print(f'infer step {run_cnt}')

            # 尝试获取最新动作（非阻塞）
            action_data = self.model_monitor.get_latest_action()
            if action_data is not None:
                logger.warning(f"time: {time.time()}")
                print(f'action step {run_cnt}')
                new_action_sequence = np.array(action_data)

                # 记录旧的 action 序列，用于可视化对比
                if self.target_action_sequence is not None:
                    old_action_sequence = self.target_action_sequence
                else:
                    old_action_sequence = new_action_sequence

                # rot6d → origin，并做抓手后处理
                if IS_6D_POSE:
                    new_action_sequence = rot6d2origin_batch(new_action_sequence)
                merge_action_sequence = self.transform_gripper(new_action_sequence)
                self.target_action_sequence = merge_action_sequence

                # 基于当前 eval_obs_state 生成新的 control 序列
                self.target_control_current = latest_obs_state(self.eval_obs_state)
                # merge_action_sequence = np.zeros((16, 24))
                # merge_action_sequence[:, 11] = 1
                # merge_action_sequence[:, 19] = 1
                if NOSUM:
                    new_control_sequence = build_robot_target_control_sequence_nosum(
                        merge_action_sequence, self.target_control_current
                    )
                else:
                    new_control_sequence = build_robot_target_control_sequence(
                        merge_action_sequence, self.target_control_current
                    )

                # 从 control_queue 中取出当前尚未发送的控制序列快照
                pending_controls = self.shared_data.get_pending_controls_array()
                if pending_controls.size > 0:
                    earliest = pending_controls[0]
                    # 左右手一起算最近点（双手 8:24 联合距离）
                    hand_dists = np.linalg.norm(new_control_sequence[:, 8:24] - earliest[8:24], axis=1)
                    start_idx = int(np.argmin(hand_dists))
                    # 使用该点的后一帧作为起点（注意边界）
                    if start_idx < new_control_sequence.shape[0] - 1:
                        start_idx += 1
                    new_control_sequence_to_send = new_control_sequence[start_idx:, :].copy()
                else:
                    start_idx = 0
                    new_control_sequence_to_send = new_control_sequence

                # 清空原队列，并从最近点开始把新预测写入队列
                self.shared_data.clear_control_queue()
                # 将第7维设置为0.8
                new_control_sequence_to_send[:, :7] = 0
                new_control_sequence_to_send[:, 7] = 0.8
                self.send_control_sequence(new_control_sequence_to_send, start_idx=start_idx)

                # 记录用于后处理 / 可视化
                self.target_control_sequence = new_control_sequence
                self.target_control_sequence_saved.append(new_control_sequence)
                self.control_sequence_saved.append(new_control_sequence)
                print(f"target_control_sequence: {new_control_sequence[:, 8]}")

                # 更新夹爪状态
                self.right_gripper = merge_action_sequence[-1][15]
                self.left_gripper = merge_action_sequence[-1][23]

                # 记录 old/new/merged 序列
                self.trajectory_recorder.record_sequence_pair(
                    old_seq=old_action_sequence,
                    new_seq=new_action_sequence,
                    merged_seq=merge_action_sequence,
                    step=self.current_step
                )

                # 记录 target_control_sequence 轨迹
                self.trajectory_recorder.record_target_sequence(
                    control_seq=self.target_control_sequence,
                    step=self.current_step
                )

                # 本次结果已消费完，可以在下一轮再发新的 obs
                waiting_for_action = False

            
            # print(end -loop_start)
            run_cnt += 1    
            # 检查运行时长（duration 单位：秒）
            if duration and self.current_step >= duration:
                    break
            
            # 控制30Hz频率
            elapsed = time.time() - loop_start
            if elapsed < RECORD_INTERVAL:
                time.sleep(RECORD_INTERVAL - elapsed)
            else:
                logger.warning(f"主循环超时: {elapsed:.3f}s")

    def stop(self):
        skip_post = os.environ.get("EVAL_WEB_WORKER", "0").strip().lower() in ("1", "true", "yes")
        # 保存 target_control_sequence 到 CSV
        if not skip_post:
            if self.target_control_sequence_saved:
                arr = np.vstack(self.target_control_sequence_saved)
                csv_path = "target_control_sequence.csv"
                np.savetxt(csv_path, arr, delimiter=",", fmt="%.6e")
                logger.info(f"已保存 target_control_sequence 到 {csv_path}，形状 {arr.shape}")

            # 保存轨迹记录并生成可视化
            logger.info("保存轨迹记录并生成可视化...")
            self.trajectory_recorder.save_all_records()
            self.trajectory_recorder.plot_3d_trajectory()  # 生成3D轨迹总图
            self.trajectory_recorder.plot_sequence_comparison()  # 生成最新序列对比图

        """停止所有线程并清理资源"""
        logger.info("停止测试器...")
        self.shared_data.stop()
        
        # 停止录制
        if self.shared_data.recording:
            self.stop_recording()
        
        # 停止线程
        for name, thread in self.threads.items():
            if name == "state":
                thread.stop()
            elif name == "control":
                thread.stop()
            thread.join(timeout=2.0)

        if getattr(self, "orbbec_cam", None) is not None:
            self.orbbec_cam.stop()
        rcm = getattr(self, "_ros_camera_manager", None)
        if rcm is not None:
            try:
                rcm.disconnect()
            except Exception as e:
                logger.warning(f"ROS 相机断开异常: {e}")

        # 清理 RealSense ZMQ 发送线程
        for t in self.camera_threads:
            t.join(timeout=1.0)

        logger.info("测试器已停止")

# ===================== 使用示例 =====================
def demo():
    """演示如何使用RealEnvTester"""
    # 1. 创建测试器实例
    xrt.init()
    tester = RealEnvTester()
    
    try:
        seq1 = np.zeros((20, 16))

        # xyz：沿 x 轴移动
        for i in range(16):
            seq1[i, 0] = 0.05 * i   # x
            seq1[i, 1] = 0.0       # y
            seq1[i, 2] = 0.0       # z

        # wxyz：单位四元数（无旋转）
        seq1[:, 3:7] = np.array([1.0, 0.0, 0.0, 0.0])

        seq2 = np.zeros((20, 16))

        # xyz：沿 z 轴移动
        for i in range(16):
            seq2[i, 0] = 0.0   # x
            seq2[i, 1] = 0.0       # y
            seq2[i, 2] = 0.05 * i       # z

        # wxyz：单位四元数（无旋转）
        seq2[:, 3:7] = np.array([1.0, 0.0, 0.0, 0.0])
        
        # # 4. 开始录制
        tester.start_recording()
        
        # # 5. 运行10秒（30Hz采集数据）
        tester.run(duration=DURATION_TIME)
        # tester.send_control_sequence(control_sequence)
        
        # 6. 停止录制
        tester.stop_recording()
        
    finally:
        # 7. 停止测试器
        tester.stop()

if __name__ == "__main__":
    demo()